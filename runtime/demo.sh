#!/bin/sh
# Compare the pinned Stories15M assets using the same raw prefix.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "${FOLD_DEMO_DIR:-$here/../.local/runtime}"
prompt=${1:-Once upon a time, there was a little}
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
show_sample() {
    label=$1
    shift
    printf '\n%s\n%s' "$label" "$prompt"
    if [ "${VERBOSE:-0}" = 1 ]; then
        ./run-local "$@"
    else
        # Keep diagnostics visible on error. Never save a user's prompt.
        status=0
        message=$(./run-local "$@" 2>&1 1>&3) || status=$?
        if [ "$status" != 0 ]; then
            printf '\n%s\n' "$message" >&2
            exit "$status"
        fi
    fi
}
exec 3>&1
shasum -a 256 -c "$here/demo.sha256" >/dev/null
show_sample 'Full precision' stories-f32.gguf stock "$prompt"
show_sample 'Quantized' stories-q4.gguf stock "$prompt"
show_sample 'Quantized + rank-16 correction' stories-q4.gguf stock "$prompt" "$here/evidence/rank16.map"
