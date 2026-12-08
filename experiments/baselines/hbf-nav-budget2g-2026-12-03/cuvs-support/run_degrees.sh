#!/bin/bash
# Remote authorized GPU1 support-only continuation; run after initial R32 build.
set -u
PY=/dev/shm/hbf-nav-budget2g-kec23008-20261203/cuvs2610/bin/python
ROOT=/home/kec23008/hbf-nav-budget2g-2026-12-03/cuvs-support
TMP=/dev/shm/hbf-nav-budget2g-kec23008-20261203
BASE=/home/kec23008/docker-sys/OOD-ANNS/data/LAION25M/img_emb/img_emb_0.npy
QUERY=/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
for degree in 32 4 8 16; do
 out="$TMP/support-v4-pq64-r$degree"
 "$PY" "$ROOT/smoke_support.py" build --out "$out" --gpu 1 --base "$BASE" --queries "$QUERY" --pq 64 --degree "$degree" --authorized-gpu-window > "$ROOT/r$degree-v4.log" 2>&1
 rc=$?
 echo "degree=$degree build_search_exit=$rc"
 if [[ "$rc" == 72 ]]; then exit 72; fi
 if [[ "$rc" != 0 ]] && grep -q 'Foreign GPU context' "$ROOT/r$degree-v4.log"; then exit 72; fi
done
