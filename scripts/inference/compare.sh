#!/usr/bin/env bash
# Run Frozen, Fixed and Meta on the same prepared input with the paper budget.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: compare.sh CONFIG CASE BASIS OUTPUT_DIRECTORY" >&2
    exit 2
fi
config=$1
episode=$2
basis=$3
out=$4
for variant in frozen fixed meta; do
    if [ -e "$out/$variant.npz" ]; then
        echo "Output already exists: $out/$variant.npz" >&2
        exit 1
    fi
done
for variant in frozen fixed meta; do
    args=(--config "$config" --case "$episode" --mode "$variant" --output "$out/$variant.npz")
    if [ "$variant" = meta ]; then
        args+=(--basis "$basis")
    fi
    python -m motionttt infer "${args[@]}"
done
