package dev.flower.android

import java.nio.ByteBuffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class QuantizationTest {

    @Test
    fun testEmptyArrayRoundtrip() {
        val empty = FloatArray(0)
        val quantized = Quantization.quantizeToInt4(empty)
        assertEquals(0, quantized.originalLength)
        assertEquals(0, quantized.buffer.remaining())
        assertEquals(0, quantized.scales.size)

        val restored = Quantization.dequantizeFromInt4(quantized)
        assertEquals(0, restored.size)
    }

    @Test
    fun testZeroArrayRoundtrip() {
        val zeros = FloatArray(128) { 0.0f }
        val quantized = zeros.quantizeInt4(blockSize = 64)
        val restored = quantized.dequantize()

        assertEquals(zeros.size, restored.size)
        for (i in zeros.indices) {
            assertEquals(0.0f, restored[i], 1e-6f)
        }
    }

    @Test
    fun testLowMagnitudeNonzeroBlocksPreserved() {
        // Values below previous 1e-8f threshold must not round to zero
        val lowValues = FloatArray(64) { 1e-9f }
        val quantized = lowValues.quantizeInt4(blockSize = 64)
        val restored = quantized.dequantize()

        assertEquals(lowValues.size, restored.size)
        for (i in lowValues.indices) {
            assertTrue("Expected nonzero value, got ${restored[i]}", restored[i] > 0.0f)
            assertEquals(1e-9f, restored[i], 1e-10f)
        }
    }

    @Test
    fun testLargeBlockSizeNoIntegerOverflow() {
        // Test ceiling calculation does not overflow when blockSize is near Int.MAX_VALUE
        val data = FloatArray(3) { 1.0f }
        val largeEvenBlockSize = (Int.MAX_VALUE - 1) // 2147483646, positive even integer
        val quantized = data.quantizeInt4(blockSize = largeEvenBlockSize)
        assertEquals(1, quantized.scales.size)
        assertEquals(3, quantized.originalLength)

        val restored = quantized.dequantize()
        assertEquals(3, restored.size)
        for (i in data.indices) {
            assertEquals(1.0f, restored[i], 0.2f)
        }
    }

    @Test
    fun testTruncatedBufferRejected() {
        val original = FloatArray(64) { 1.0f }
        val quantized = original.quantizeInt4(blockSize = 64)

        // Provide a truncated buffer with fewer bytes than required (32 required, give 10)
        val truncatedBuffer = ByteBuffer.allocate(10)
        val invalidQuantized = QuantizedBuffer(
            buffer = truncatedBuffer,
            scales = quantized.scales,
            originalLength = 64,
            blockSize = 64
        )

        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(invalidQuantized)
        }
    }

    @Test
    fun testTrailingPackedBytesRejected() {
        val original = floatArrayOf(1.0f, -1.0f, 0.5f, -0.5f)
        val quantized = original.quantizeInt4(blockSize = 4)

        // Understating originalLength leaves trailing packed bytes that contradict the declared length
        val inconsistent = QuantizedBuffer(
            buffer = quantized.buffer.duplicate(),
            scales = quantized.scales,
            originalLength = 2,
            blockSize = 4
        )

        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(inconsistent)
        }
    }

    @Test
    fun testSurplusScalesRejected() {
        val original = floatArrayOf(1.0f, -1.0f, 2.0f, -2.0f)
        val quantized = original.quantizeInt4(blockSize = 2) // produces 2 scales

        // Reporting a larger blockSize expects only 1 scale, so 2 scales must be rejected
        val inconsistent = QuantizedBuffer(
            buffer = quantized.buffer.duplicate(),
            scales = quantized.scales,
            originalLength = 4,
            blockSize = 4
        )

        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(inconsistent)
        }
    }

    @Test
    fun testEmptyLengthWithNonEmptyPayloadRejected() {
        val nonEmptyBuffer = QuantizedBuffer(
            buffer = ByteBuffer.allocate(1),
            scales = FloatArray(0),
            originalLength = 0,
            blockSize = 64
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(nonEmptyBuffer)
        }

        val nonEmptyScales = QuantizedBuffer(
            buffer = ByteBuffer.allocate(0),
            scales = floatArrayOf(1.0f),
            originalLength = 0,
            blockSize = 64
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(nonEmptyScales)
        }
    }

    @Test
    fun testInvalidBlockSize() {
        val data = FloatArray(16) { 1.0f }
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.quantizeToInt4(data, blockSize = 0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.quantizeToInt4(data, blockSize = 63)
        }
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.quantizeToInt4(data, blockSize = -2)
        }
    }

    @Test
    fun testNonFiniteValuesRejected() {
        val nanData = floatArrayOf(Float.NaN, 0.0f)
        assertThrows(IllegalArgumentException::class.java) {
            nanData.quantizeInt4()
        }

        val infData = floatArrayOf(Float.POSITIVE_INFINITY, 1.0f)
        assertThrows(IllegalArgumentException::class.java) {
            infData.quantizeInt4()
        }

        val negInfData = floatArrayOf(0.5f, Float.NEGATIVE_INFINITY)
        assertThrows(IllegalArgumentException::class.java) {
            negInfData.quantizeInt4()
        }
    }

    @Test
    fun testMaxFiniteInputRoundtrips() {
        // Blocks with Float.MAX_VALUE must quantize and dequantize cleanly without false rejection
        val data = floatArrayOf(Float.MAX_VALUE, -Float.MAX_VALUE, 0.0f)
        val quantized = data.quantizeInt4()
        val restored = quantized.dequantize()
        assertEquals(3, restored.size)
        assertTrue(restored[0].isFinite())
        assertTrue(restored[1].isFinite())
        assertEquals(0.0f, restored[2], 0.0f)
    }

    @Test
    fun testOverflowingDecodedProductRejected() {
        // A valid excess-8 nibble (+7 -> 0xF) multiplied by a scale > Float.MAX_VALUE / 7 overflows
        val buffer = ByteBuffer.wrap(byteArrayOf(0xFF.toByte())) // q0 = +7, q1 = +7
        val invalidQuantized = QuantizedBuffer(
            buffer = buffer,
            scales = floatArrayOf(Float.MAX_VALUE / 6.0f),
            originalLength = 2,
            blockSize = 64
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(invalidQuantized)
        }
    }

    @Test
    fun testUnusedZeroNibbleCodeRejected() {
        // Excess-8 wire domain is [1, 15] for [-7, 7]; code 0 (-8) is never emitted and must fail
        val badHigh = QuantizedBuffer(
            buffer = ByteBuffer.wrap(byteArrayOf(0x08.toByte())),
            scales = floatArrayOf(1.0f),
            originalLength = 2,
            blockSize = 64
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(badHigh)
        }

        val badLow = QuantizedBuffer(
            buffer = ByteBuffer.wrap(byteArrayOf(0x80.toByte())),
            scales = floatArrayOf(1.0f),
            originalLength = 2,
            blockSize = 64
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(badLow)
        }
    }

    @Test
    fun testNonPaddingOddTailNibbleRejected() {
        val original = floatArrayOf(1.0f, -1.0f, 0.5f, 1.0f)
        val quantized = original.quantizeInt4(blockSize = 4)

        // Relabeling an even-length payload as odd leaves a non-padding low nibble (!= 8)
        val shortened = QuantizedBuffer(
            buffer = quantized.buffer.duplicate(),
            scales = quantized.scales,
            originalLength = 3,
            blockSize = 4
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(shortened)
        }
    }

    @Test
    fun testZeroScaleWithNonzeroNibbleRejected() {
        // Zero-scale blocks must encode every used element as code 8 (q = 0)
        val badHigh = QuantizedBuffer(
            buffer = ByteBuffer.wrap(byteArrayOf(0xF8.toByte())),
            scales = floatArrayOf(0.0f),
            originalLength = 2,
            blockSize = 64
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(badHigh)
        }

        val badLow = QuantizedBuffer(
            buffer = ByteBuffer.wrap(byteArrayOf(0x8F.toByte())),
            scales = floatArrayOf(0.0f),
            originalLength = 2,
            blockSize = 64
        )
        assertThrows(IllegalArgumentException::class.java) {
            Quantization.dequantizeFromInt4(badLow)
        }
    }

    @Test
    fun testOddAndEvenLengthsFidelity() {
        val rng = Random(42)
        val testSizes = intArrayOf(1, 2, 63, 64, 65, 128, 257)

        for (size in testSizes) {
            val original = FloatArray(size) { (rng.nextFloat() * 2.0f) - 1.0f }
            val quantized = original.quantizeInt4(blockSize = 64)
            val restored = quantized.dequantize()

            assertEquals(size, restored.size)

            var sumSquaredError = 0.0
            for (i in original.indices) {
                val diff = original[i] - restored[i]
                sumSquaredError += (diff * diff)
            }
            val mse = sumSquaredError / size
            assertTrue("MSE too high for size $size: $mse", mse < 0.05)
        }
    }

    @Test
    fun testSmallMagnitudeWithZeroValues() {
        // Values in range [Float.MIN_NORMAL, 7f / Float.MAX_VALUE] alongside zeros
        // must not produce Infinity or NaN in scaling
        val data = floatArrayOf(1.5e-38f, 0.0f, -1.5e-38f, 0.0f)
        val quantized = data.quantizeInt4(blockSize = 64)
        val restored = quantized.dequantize()
        assertEquals(4, restored.size)
        assertEquals(1.5e-38f, restored[0], 1e-39f)
        assertEquals(0.0f, restored[1], 1e-45f)
        assertEquals(-1.5e-38f, restored[2], 1e-39f)
        assertEquals(0.0f, restored[3], 1e-45f)
    }

    @Test
    fun testSymmetricHalfStepRounding() {
        // With maxAbs = 7.0f, scale = 1.0f; exact half-steps must round symmetrically (Q(-x) == -Q(x))
        val data = floatArrayOf(7.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 0.0f)
        val restored = data.quantizeInt4(blockSize = 8).dequantize()

        assertEquals(7.0f, restored[0], 0.0f)
        assertEquals(0.0f, restored[1], 0.0f)
        assertEquals(0.0f, restored[2], 0.0f)
        assertEquals(2.0f, restored[3], 0.0f)
        assertEquals(-2.0f, restored[4], 0.0f)
        assertEquals(2.0f, restored[5], 0.0f)
        assertEquals(-2.0f, restored[6], 0.0f)
        assertEquals(0.0f, restored[7], 0.0f)
    }

    @Test
    fun testCompressionPayloadRatio() {
        val count = 1024
        val rawBytes = count * 4 // float32 = 4 bytes per float -> 4096 bytes
        val data = FloatArray(count) { it.toFloat() * 0.01f }

        val quantized = data.quantizeInt4(blockSize = 64)
        val packedBytes = quantized.buffer.remaining() // 512 bytes

        assertEquals(rawBytes / 8, packedBytes)
    }
}
