#!/usr/bin/env bash
# Run from the repo root. Use GROUP=test for the 1024 common held-out queries,
# GROUP=cal to choose the range of L on the independent tuning queries.
set -eu
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
folder=build/tier30/graph
group=${GROUP:-test}
pq=${PQ_BYTES:-128}
outgroup=$group
prefix="$folder/laion"
if [[ "$pq" == 224 ]]; then
    outgroup="${group}224"
    prefix="$folder/pq224/laion"
    if [[ ! -e "${prefix}_disk_metadata.bin" ]]; then
        ln -sfn ../laion_disk_metadata.bin "${prefix}_disk_metadata.bin"
    fi
elif [[ "$pq" != 128 ]]; then
    exit 2
fi
mode=${MODE:-2}
rep=${REP:-0}
n=${QUERIES:-1024}
export BANG_HBF_IMAGE="$folder/graph.f16.pages"
for L in "$@"; do
    dest="$folder/$outgroup.L$L.r$rep.m$mode"
    if [[ -f "$dest.ok" ]]; then continue; fi
    if [[ "$rep" -ge 2 && -f /dev/shm/anns-hbf-laion30.fixture ]]; then
        export BANG_HBF_FIXTURE_CACHE=/dev/shm/anns-hbf-laion30.fixture
        echo "$BANG_HBF_FIXTURE_CACHE" > "$dest.fixture"
    fi
    flock build/laion-ivf/scale/data/30m.gpu.lock "$folder/bang" "$prefix" "$folder/$group.queries" "$dest" "$L" "$n" "$mode" > "$dest.log" 2>&1
    touch "$dest.ok"
done
