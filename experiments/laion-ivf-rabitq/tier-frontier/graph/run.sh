#!/usr/bin/env bash
set -eu
source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
dir=build/tier-frontier/graph
lock=build/laion-ivf/scale/data/30m.gpu.lock
count=${BANG_COUNT:-1024}
for L in "$@"; do
    (
        flock 9
        for mode in native emulator trace; do
            args=("$dir/laion" "$dir/query.bin" "$dir/L$L.$mode" "$L" "$count")
            case "$mode" in
              native) "$dir/bang" "${args[@]}" 0 > "$dir/L$L.$mode.log" 2>&1 ;;
              trace) BANG_HBF_IMAGE="$dir/graph.f16.pages" "$dir/bang" "${args[@]}" 1 > "$dir/L$L.$mode.log" 2>&1 ;;
              emulator) BANG_HBF_IMAGE="$dir/graph.f16.pages" "$dir/bang" "${args[@]}" 2 > "$dir/L$L.$mode.log" 2>&1 ;;
            esac
        done
    ) 9>"$lock"
done
