package dev.flower.android

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.round

/**
 * Encapsulates packed INT4 quantized tensor data with per-block scale factors.
 *
 * Wire format: each float is symmetrically quantized and clipped to `[-7, 7]`, then biased by `+8`
 * (excess-8, nibble range `[1, 15]`). Pairs of elements pack into one byte with the first element
 * in the high nibble (`bits 4..7`) and the second in the low nibble (`bits 0..3`); an odd-length
 * final block pads the unused low nibble with `8` (`q = 0`).
 *
 * @property buffer Packed byte buffer holding two excess-8 INT4 nibbles per byte (high nibble first).
 * @property scales Per-block float32 scale factors (exactly one scale per block).
 * @property originalLength Number of scalar float elements before quantization.
 * @property blockSize Number of elements per quantization block.
 */
data class QuantizedBuffer(
    val buffer: ByteBuffer,
    val scales: FloatArray,
    val originalLength: Int,
    val blockSize: Int = 64
) {
    // Compare scales by element content instead of FloatArray reference identity, and delegate
    // buffer comparison/hashing to ByteBuffer's remaining [position, limit) range so equals and
    // hashCode stay consistent across reconstructed buffers.
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false

        other as QuantizedBuffer

        if (originalLength != other.originalLength) return false
        if (blockSize != other.blockSize) return false
        if (!scales.contentEquals(other.scales)) return false
        if (buffer != other.buffer) return false

        return true
    }

    override fun hashCode(): Int {
        var result = buffer.hashCode()
        result = 31 * result + scales.contentHashCode()
        result = 31 * result + originalLength
        result = 31 * result + blockSize
        return result
    }
}

/**
 * Utility functions for block-wise INT4 tensor quantization and dequantization
 * to reduce edge-to-server communication payload size in mobile federated learning.
 */
object Quantization {

    // Round ties to even via kotlin.math.round so quantization is strictly sign-symmetric
    // (Q(-x) == -Q(x)) on exact half-steps without the +Inf tie bias of roundToInt().
    private fun quantizeNibble(value: Float, invScaleDouble: Double): Int =
        (round(value.toDouble() * invScaleDouble).toInt().coerceIn(-7, 7) + 8) and 0x0F

    /**
     * Quantize a FloatArray into packed INT4 nibbles with per-block scaling.
     *
     * Quantized integers in `[-7, 7]` are stored in excess-8 (`q + 8`) with the earlier element in
     * the high nibble (`bits 4..7`) and the following element in the low nibble (`bits 0..3`),
     * padding an odd-length tail with `8` (`q = 0`).
     *
     * @param floats Input array of floating-point values.
     * @param blockSize Number of elements per block. Must be positive and even.
     * @return [QuantizedBuffer] containing packed bytes and per-block scales.
     */
    fun quantizeToInt4(floats: FloatArray, blockSize: Int = 64): QuantizedBuffer {
        // Even blockSize ensures every block except possibly the last ends on a full byte boundary.
        require(blockSize > 0 && blockSize % 2 == 0) {
            "blockSize must be a positive even integer, got $blockSize"
        }

        // Fast-path empty inputs with zero bytes and zero scales so round-trips stay exact.
        val totalElements = floats.size
        if (totalElements == 0) {
            return QuantizedBuffer(
                buffer = ByteBuffer.allocate(0),
                scales = FloatArray(0),
                originalLength = 0,
                blockSize = blockSize
            )
        }

        // Avoid integer overflow in ceiling division
        val numBlocks = totalElements / blockSize + if (totalElements % blockSize != 0) 1 else 0
        val scales = FloatArray(numBlocks)
        val packedBytesCount = totalElements / 2 + (totalElements % 2)
        val packedBytes = ByteArray(packedBytesCount)

        var byteIdx = 0
        var blockIdx = 0

        while (blockIdx < numBlocks) {
            val blockStart = blockIdx * blockSize
            val blockEnd = minOf(blockStart + blockSize, totalElements)

            // Reject NaN/Infinity while finding maxAbs so non-finite inputs never collapse to zero.
            var maxAbs = 0.0f
            for (i in blockStart until blockEnd) {
                val v = floats[i]
                require(v.isFinite()) {
                    "Cannot quantize non-finite value at index $i: $v"
                }
                val a = abs(v)
                if (a > maxAbs) maxAbs = a
            }

            // Zero-safe scale with double-precision reciprocal to prevent overflow to Infinity/NaN
            // when maxAbs is between Float.MIN_VALUE and 7f / Float.MAX_VALUE (e.g. 1.5e-38f).
            val scale = maxAbs / 7.0f
            val invScaleDouble = if (scale == 0.0f || maxAbs == 0.0f) {
                0.0
            } else {
                7.0 / maxAbs.toDouble()
            }
            scales[blockIdx] = scale

            // Wire format: clip quantized values to [-7, 7], shift into excess-8 (q + 8, range [1, 15]),
            // and pack two elements per byte with the first element in the high nibble (bits 4..7)
            // and the second in the low nibble (bits 0..3), padding odd-length tails with 8 (q = 0).
            var i = blockStart
            while (i < blockEnd) {
                val q0 = if (scale == 0.0f) 8 else quantizeNibble(floats[i], invScaleDouble)
                val q1 = if (i + 1 < blockEnd && scale != 0.0f) {
                    quantizeNibble(floats[i + 1], invScaleDouble)
                } else {
                    8
                }

                packedBytes[byteIdx++] = ((q0 shl 4) or q1).toByte()
                i += 2
            }
            blockIdx++
        }

        val byteBuffer = ByteBuffer.wrap(packedBytes).order(ByteOrder.LITTLE_ENDIAN)
        return QuantizedBuffer(
            buffer = byteBuffer,
            scales = scales,
            originalLength = totalElements,
            blockSize = blockSize
        )
    }

    /**
     * Dequantize packed INT4 nibbles back into a full FloatArray.
     *
     * @param quantized [QuantizedBuffer] containing packed bytes and block scales.
     * @return Reconstructed FloatArray.
     * @throws IllegalArgumentException If the buffer is truncated or metadata is inconsistent.
     */
    fun dequantizeFromInt4(quantized: QuantizedBuffer): FloatArray {
        val totalElements = quantized.originalLength
        require(totalElements >= 0) {
            "originalLength must be non-negative, got $totalElements"
        }
        val blockSize = quantized.blockSize
        require(blockSize > 0 && blockSize % 2 == 0) {
            "blockSize must be a positive even integer, got $blockSize"
        }

        // Require exact packed byte and scale counts so understated originalLength or mismatched
        // blockSize metadata fails fast instead of silently truncating or mis-scaling blocks.
        val expectedBytes = totalElements / 2 + (totalElements % 2)
        val remainingBytes = quantized.buffer.remaining()
        require(remainingBytes == expectedBytes) {
            "Packed buffer size mismatch: expected exactly $expectedBytes bytes for $totalElements elements, got $remainingBytes"
        }

        val expectedBlocks = if (totalElements == 0) {
            0
        } else {
            totalElements / blockSize + if (totalElements % blockSize != 0) 1 else 0
        }
        require(quantized.scales.size == expectedBlocks) {
            "Block scale count mismatch: expected exactly $expectedBlocks block scales, got ${quantized.scales.size}"
        }

        if (totalElements == 0) return FloatArray(0)

        // Duplicate the buffer so callers can decode without mutating the shared ByteBuffer position;
        // enforce excess-8 domain [1, 15], zero-scale code 8, odd-tail padding (8), and finite outputs.
        val restored = FloatArray(totalElements)
        val buffer = quantized.buffer.duplicate()

        var elemIdx = 0
        var blockIdx = 0

        while (elemIdx < totalElements) {
            val scale = quantized.scales[blockIdx]
            require(scale.isFinite() && scale >= 0.0f) {
                "Scale at block $blockIdx is non-finite or negative: $scale"
            }
            val blockEnd = minOf((blockIdx + 1) * blockSize, totalElements)

            while (elemIdx < blockEnd) {
                val b = buffer.get().toInt()
                val raw0 = (b shr 4) and 0x0F
                require(raw0 in 1..15 && (scale != 0.0f || raw0 == 8)) {
                    if (scale == 0.0f) {
                        "Invalid nonzero high nibble $raw0 for zero-scale block $blockIdx at index $elemIdx"
                    } else {
                        "Invalid excess-8 INT4 high nibble at index $elemIdx: expected 1..15, got $raw0"
                    }
                }
                val q0 = raw0 - 8
                val v0 = q0 * scale
                require(v0.isFinite()) {
                    "Decoded non-finite value at index $elemIdx: $v0"
                }
                restored[elemIdx++] = v0

                val raw1 = b and 0x0F
                if (elemIdx < blockEnd) {
                    require(raw1 in 1..15 && (scale != 0.0f || raw1 == 8)) {
                        if (scale == 0.0f) {
                            "Invalid nonzero low nibble $raw1 for zero-scale block $blockIdx at index $elemIdx"
                        } else {
                            "Invalid excess-8 INT4 low nibble at index $elemIdx: expected 1..15, got $raw1"
                        }
                    }
                    val q1 = raw1 - 8
                    val v1 = q1 * scale
                    require(v1.isFinite()) {
                        "Decoded non-finite value at index $elemIdx: $v1"
                    }
                    restored[elemIdx++] = v1
                } else {
                    // Reject non-padding trailing nibbles so understating an even length by one fails fast.
                    require(raw1 == 8) {
                        "Invalid odd-length padding nibble: expected 8 (q = 0), got $raw1"
                    }
                }
            }
            blockIdx++
        }

        return restored
    }
}

// Convenience Kotlin extensions delegating to [Quantization] with default block settings.
fun FloatArray.quantizeInt4(blockSize: Int = 64): QuantizedBuffer =
    Quantization.quantizeToInt4(this, blockSize)

fun QuantizedBuffer.dequantize(): FloatArray =
    Quantization.dequantizeFromInt4(this)
