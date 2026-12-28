# Source this file -- do not execute it -- in the shell that will start the
# SuperLink, after `ROCR_VISIBLE_DEVICES` (if any) is set and before `flwr
# run`:
#
#   source amdgpu-set-hip-visible-devices.sh
#
# It derives HIP_VISIBLE_DEVICES from how many devices ROCR_VISIBLE_DEVICES
# already leaves visible, without disturbing ROCR_VISIBLE_DEVICES itself, so
# that Ray's AMD GPU discovery and ROCr agree. See "Set HIP_VISIBLE_DEVICES
# for Ray" in how-to-run-simulations-on-amd-gpus.rst for the full rationale.
#
# Requires Bash: here-strings (<<<), `read -ra`, and `[[ =~ ]]` regex
# matching are not POSIX sh features. Run with `bash`/`source`, not `sh` or
# a POSIX-only shell such as dash (the default /bin/sh on Debian/Ubuntu).

# ROCR_VISIBLE_DEVICES may only be a plain shell variable, not an exported
# one (e.g. a setup script assigned it without `export`, then was merely
# sourced). A child process would then inherit no ROCr filter at all, while
# HIP_VISIBLE_DEVICES is still derived below as if that filter applied,
# pointing the child at the wrong physical device. Export it unconditionally
# before anything else below relies on its value.
_amdgpu_export_rocr_visible_devices() {
    [ -n "${ROCR_VISIBLE_DEVICES+x}" ] && export ROCR_VISIBLE_DEVICES
    return 0
}

# Prints the number of physical AMD GPUs reported by KFD topology sysfs, or
# nothing if that topology cannot be verified (missing, or partially
# unreadable, which undercounts just as surely as a fully unreadable one).
_amdgpu_count_physical_gpus() {
    [ -d /sys/class/kfd/kfd/topology/nodes ] || return 0
    local n=0 n_total=0 n_read=0 node_dir gpu_id_file gpu_id
    for node_dir in /sys/class/kfd/kfd/topology/nodes/*/; do
        n_total=$((n_total + 1))
        # The GPU ID lives in the sibling `gpu_id` file, not as a `gpu_id`
        # row inside `properties` -- a CPU-only node reports `gpu_id` 0, so
        # only non-zero IDs count as a physical GPU.
        gpu_id_file="${node_dir}gpu_id"
        [ -r "$gpu_id_file" ] || continue
        n_read=$((n_read + 1))
        gpu_id=$(cat "$gpu_id_file")
        if [ -n "$gpu_id" ] && [ "$gpu_id" != "0" ]; then
            n=$((n + 1))
        fi
    done
    if [ "$n_total" -eq 0 ] || [ "$n_read" -ne "$n_total" ]; then
        return
    fi
    echo "$n"
}

# Prints the number of devices ROCR_VISIBLE_DEVICES leaves visible to ROCr,
# or nothing (plus a WARNING on stderr) if that count cannot be safely
# derived. Assumes ROCR_VISIBLE_DEVICES has already been exported by
# _amdgpu_export_rocr_visible_devices.
_amdgpu_rocr_device_count() {
    [ -n "${ROCR_VISIBLE_DEVICES+x}" ] || return 0

    # An empty string, the `-1` sentinel, and Slurm's `NoDevFiles` sentinel
    # (exported when a GPU GRES allocation has no bound device files) all
    # mean "no device visible" -- zero, not "one listed entry".
    if [ -z "$ROCR_VISIBLE_DEVICES" ] || [ "$ROCR_VISIBLE_DEVICES" = "-1" ] ||
        [ "$ROCR_VISIBLE_DEVICES" = "NoDevFiles" ]; then
        echo 0
        return
    fi

    # A leading, trailing, or doubled separator (e.g. `,0`, `0,`, or `0,,1`)
    # leaves an empty field that a plain comma count would read as a listed
    # device.
    if [[ "$ROCR_VISIBLE_DEVICES" =~ (^,|,,|,$) ]]; then
        echo "WARNING: ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES has a" \
             "leading, trailing, or doubled comma -- the number of" \
             "devices it exposes cannot be derived from it. Fix" \
             "ROCR_VISIBLE_DEVICES itself and re-run this snippet." >&2
        return
    fi

    # `read` (used below) reads only a single line, so an embedded newline
    # would silently hide every entry after the first from parsing while
    # the full, unparsed value is still what gets inspected in warnings and
    # exported downstream.
    if [[ "$ROCR_VISIBLE_DEVICES" == *$'\n'* ]]; then
        echo "WARNING: ROCR_VISIBLE_DEVICES contains an embedded newline --" \
             "only the text up to the first newline would be parsed," \
             "silently hiding any entries after it, so the number of" \
             "devices it exposes cannot be safely derived from it. Fix" \
             "ROCR_VISIBLE_DEVICES itself and re-run this snippet." >&2
        return
    fi

    local ids id norm=() bad_id=0 has_numeric=0 has_uuid=0 trimmed_id
    IFS=',' read -ra ids <<<"$ROCR_VISIBLE_DEVICES"
    for id in "${ids[@]}"; do
        if [[ "$id" =~ ^[0-9]+$ ]]; then
            # ROCr treats `0` and `00` as the same ordinal, but they are two
            # distinct strings to a raw-string comparison -- normalize
            # before checking for duplicates below.
            trimmed_id="${id#"${id%%[!0]*}"}"
            [ -z "$trimmed_id" ] && trimmed_id=0
            norm+=("$trimmed_id")
            has_numeric=1
        elif [[ "$id" =~ ^GPU-[0-9a-fA-F]+$ ]]; then
            # ROCR_VISIBLE_DEVICES also accepts a `GPU-<hex>` UUID in place
            # of a numeric ordinal. Hex digits are case-insensitive to ROCr
            # but not to a raw-string comparison -- lowercase before storing.
            norm+=("${id,,}")
            has_uuid=1
        else
            # Neither a numeric ordinal nor the documented `GPU-<hex>` UUID
            # syntax, e.g. a typo like `bogus`.
            bad_id=1
        fi
    done

    if [ "$bad_id" -eq 1 ]; then
        echo "WARNING: ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES has an" \
             "entry that is neither a numeric ordinal nor a GPU-<hex>" \
             "UUID -- the number of devices it exposes cannot be" \
             "derived from it. Fix ROCR_VISIBLE_DEVICES itself and" \
             "re-run this snippet." >&2
        return
    fi

    if [ "$has_numeric" -eq 1 ] && [ "$has_uuid" -eq 1 ]; then
        # This snippet has no way to resolve a UUID back to a physical
        # device and check whether it names the same GPU as one of the
        # numeric entries (e.g. `0,GPU-<uuid-of-0>`).
        echo "WARNING: ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES mixes" \
             "numeric ordinals and GPU-<hex> UUIDs -- this snippet" \
             "cannot tell whether an ordinal and a UUID name the same" \
             "physical GPU, so the number of distinct devices it" \
             "exposes cannot be derived from it. Resolve every entry" \
             "to the same identifier form (all ordinals or all UUIDs)" \
             "and re-run this snippet." >&2
        return
    fi

    local dup
    dup=$(printf '%s\n' "${norm[@]}" | sort | uniq -d)
    if [ -n "$dup" ]; then
        echo "WARNING: ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES" \
             "repeats ordinal(s) $dup once leading zeros are" \
             "normalized -- the number of distinct devices it" \
             "exposes cannot be derived from it. Fix" \
             "ROCR_VISIBLE_DEVICES itself and re-run this snippet." >&2
        return
    fi

    if [ "$has_uuid" -eq 1 ]; then
        # The on-disk `unique_id` encoding is not guaranteed stable across
        # ROCm versions, so a UUID can be neither confirmed nor ruled out
        # without an external tool.
        echo "WARNING: ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES" \
             "names a GPU-<hex> UUID -- this snippet cannot" \
             "verify it corresponds to a physical AMD GPU on" \
             "this host, so the number of devices it exposes" \
             "cannot be safely derived from it. Confirm the" \
             "UUID with \`rocm-smi --showuniqueid\` (or" \
             "equivalent) before trusting HIP_VISIBLE_DEVICES" \
             "below, or switch ROCR_VISIBLE_DEVICES to numeric" \
             "ordinals and re-run this snippet." >&2
        return
    fi

    local phys_n
    phys_n="$(_amdgpu_count_physical_gpus)"
    if [ -z "$phys_n" ]; then
        echo "WARNING: ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES" \
             "is syntactically well-formed, but" \
             "/sys/class/kfd/kfd/topology/nodes is" \
             "missing, or its per-node gpu_id files are" \
             "hidden/unreadable, on this host (e.g. a" \
             "container without KFD topology mounted, or" \
             "with a partial/restricted sysfs mount), so" \
             "its entries cannot be confirmed to name" \
             "real AMD GPUs. The number of devices it" \
             "exposes cannot be safely derived from it;" \
             "verify manually if ClientApps see no usable" \
             "GPU." >&2
        return
    fi

    local bad_ordinal=0
    for trimmed_id in "${norm[@]}"; do
        if [ "${#trimmed_id}" -gt "${#phys_n}" ] ||
            { [ "${#trimmed_id}" -eq "${#phys_n}" ] &&
                [ "$trimmed_id" -ge "$phys_n" ]; }; then
            bad_ordinal=1
        fi
    done
    if [ "$bad_ordinal" -eq 1 ]; then
        echo "WARNING: ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES" \
             "names an ordinal that does not" \
             "correspond to any of the $phys_n AMD" \
             "GPU(s) this host exposes (per" \
             "/sys/class/kfd/kfd/topology/nodes) --" \
             "the number of devices it exposes cannot" \
             "be derived from it. Fix" \
             "ROCR_VISIBLE_DEVICES itself and re-run" \
             "this snippet." >&2
        return
    fi

    echo "${#ids[@]}"
}

# Sets HIP_VISIBLE_DEVICES to select every device the already-derived count
# ($1, empty if unknown) leaves visible. Only called when HIP_VISIBLE_DEVICES
# was not already set -- an existing value may deliberately select a subset.
_amdgpu_synthesize_hip_visible_devices() {
    local n="$1"
    [ -z "$n" ] && return
    if [ "$n" -gt 0 ]; then
        export HIP_VISIBLE_DEVICES="$(seq -s, 0 $((n - 1)))"
    else
        export HIP_VISIBLE_DEVICES=""
    fi
}

# Validates an already-set HIP_VISIBLE_DEVICES against the derived device
# count ($1, empty if unknown) and exports it once it passes. Ray sizes its
# advertised GPU resources from the length of this mask, so a malformed or
# out-of-range value silently lets Ray schedule onto the wrong device, or
# none at all.
_amdgpu_validate_hip_visible_devices() {
    local n="$1"
    # Bash's arithmetic expansion (used below to normalize each ordinal)
    # silently wraps a too-large all-digit value instead of erroring --
    # `$((10#18446744073709551616))` evaluates to `0` with exit status 0.
    # The digit-length comparison against this bound catches that case
    # without doing arithmetic on the offending value.
    local bash_int_max="9223372036854775807"
    local bad_syntax=0 bad_range=0

    # A trailing comma leaves `read -ra` one field short of what Ray gets
    # from splitting the raw string itself, so check the raw string before
    # trusting the parsed array's field count.
    if [[ "$HIP_VISIBLE_DEVICES" == *, ]]; then
        bad_syntax=1
    fi

    # `read` (used below) reads only a single line, so an embedded newline
    # would silently hide every entry after the first from validation while
    # the full, unparsed value -- newline and all -- is what Ray actually
    # splits and what gets exported below if validation otherwise passes.
    if [[ "$HIP_VISIBLE_DEVICES" == *$'\n'* ]]; then
        bad_syntax=1
    fi

    local hip_ids id norm_ids=() trimmed_id
    IFS=',' read -ra hip_ids <<<"$HIP_VISIBLE_DEVICES"
    for id in "${hip_ids[@]}"; do
        if ! [[ "$id" =~ ^[0-9]+$ ]]; then
            bad_syntax=1
            continue
        fi
        # Compare digit-string lengths rather than `[ "$id" -ge "$n" ]`
        # directly: an all-digit ordinal outside Bash's integer range makes
        # that comparison fail with "integer expression expected", which an
        # `||` chain would otherwise silently treat as false.
        trimmed_id="${id#"${id%%[!0]*}"}"
        [ -z "$trimmed_id" ] && trimmed_id=0
        if [ -n "$n" ] &&
            { [ "${#trimmed_id}" -gt "${#n}" ] ||
                { [ "${#trimmed_id}" -eq "${#n}" ] && [ "$trimmed_id" -ge "$n" ]; }; }; then
            bad_range=1
        elif [ "${#trimmed_id}" -gt "${#bash_int_max}" ] ||
            { [ "${#trimmed_id}" -eq "${#bash_int_max}" ] &&
                [[ "$trimmed_id" > "$bash_int_max" ]]; }; then
            # Equal-length arm uses `[[ > ]]` (lexicographic), not
            # `[ -ge ]`/`-gt`: at this digit length the value itself can
            # exceed what arithmetic comparison can represent.
            bad_syntax=1
        else
            norm_ids+=("$((10#$id))")
        fi
    done

    local dup
    dup=$(printf '%s\n' "${norm_ids[@]}" | sort -n | uniq -d | paste -sd ',')

    if [ "$bad_syntax" -eq 1 ] || [ "$bad_range" -eq 1 ]; then
        if [ -n "$n" ]; then
            echo "WARNING: HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES is not a" \
                 "valid selection of ordinals 0..$((n - 1)) -- the only" \
                 "ordinals ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES exposes" \
                 "after filtering -- or it has a stray leading, trailing, or" \
                 "doubled comma. This usually means a physical device ID was" \
                 "copied in verbatim, or a separator was left over from" \
                 "editing the list; left unchanged, so Ray will see no usable" \
                 "GPU. Unset HIP_VISIBLE_DEVICES and re-run this snippet, or" \
                 "correct it to ordinals in that range with no stray" \
                 "separators." >&2
        else
            echo "WARNING: HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES is not a" \
                 "well-formed comma-separated list of ordinals -- it has a" \
                 "non-numeric value, a value too large to represent, or a" \
                 "stray leading, trailing, or doubled comma." \
                 "ROCR_VISIBLE_DEVICES is not set, so no known bound exists" \
                 "to validate ordinals against; left unchanged, so Ray may" \
                 "advertise the wrong number of GPU slots or none at all." \
                 "Correct it to a well-formed comma-separated list of" \
                 "ordinals." >&2
        fi
        return
    fi

    if [ -n "$dup" ]; then
        echo "WARNING: HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES repeats" \
             "ordinal(s) $dup once leading zeros are normalized -- Ray" \
             "sizes its advertised GPU resources from the length of this" \
             "mask, so a repeated ordinal creates two schedulable slots" \
             "that both map to the same ROCr-visible device, letting" \
             "concurrent ClientApps collide on it. Left unchanged, so" \
             "remove the duplicate and re-run this snippet." >&2
        return
    fi

    if [ -z "$n" ]; then
        echo "WARNING: HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES is" \
             "syntactically valid, but no device-count bound is" \
             "known (ROCR_VISIBLE_DEVICES is unset or could not be" \
             "parsed) to confirm these ordinals actually exist --" \
             "Ray will still size its advertised GPU resources from" \
             "this mask. Exported as-is; verify each ordinal maps" \
             "to a real device if ClientApps still see no usable" \
             "GPU." >&2
    fi

    # HIP_VISIBLE_DEVICES was already set, but may only be a plain shell
    # variable, not an exported one -- Ray subprocesses would then still
    # only inherit ROCR_VISIBLE_DEVICES and hit its import guard.
    export HIP_VISIBLE_DEVICES
}

_amdgpu_export_rocr_visible_devices
_amdgpu_n="$(_amdgpu_rocr_device_count)"
if [ -z "${HIP_VISIBLE_DEVICES+x}" ]; then
    _amdgpu_synthesize_hip_visible_devices "$_amdgpu_n"
else
    _amdgpu_validate_hip_visible_devices "$_amdgpu_n"
fi
unset _amdgpu_n
unset -f _amdgpu_export_rocr_visible_devices _amdgpu_count_physical_gpus \
    _amdgpu_rocr_device_count _amdgpu_synthesize_hip_visible_devices \
    _amdgpu_validate_hip_visible_devices
