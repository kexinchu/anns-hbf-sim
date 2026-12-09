#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-simulator-v9-20261204
# This PID is the already running primary sweep; never launch another copy.
while kill -0 188675 2>/dev/null; do sleep 5; done
python3 - <<'PY'
import json
rows=[json.loads(x) for x in open('primary.jsonl')]
assert len(rows)==200
assert len({(r['query'],r['k']) for r in rows})==200
PY
mkdir -p no-overlap
cd no-overlap
for name in cosim_hbxim libbackend.so queries.f32 gt.u32 guard.py; do ln -sf ../"$name" "$name"; done
python3 guard.py ./cosim_hbxim 112 120 0 0 2048 1024 0 20 16 control0.jsonl >control0.log 2>&1
python3 guard.py ./cosim_hbxim 112 120 4 4 2048 1024 0 20 16 control4.jsonl >control4.log 2>&1
cd ..
/home/kec23008/miniconda3/bin/python audit_navigation.py >navigation_audit.log 2>&1
python3 analyze.py >analysis.log 2>&1
touch COMPLETE
