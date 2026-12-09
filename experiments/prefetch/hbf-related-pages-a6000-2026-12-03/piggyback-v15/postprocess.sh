#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-piggyback-v15-20261206
test -f RUN_COMPLETE
python3 analyze.py >analysis.log
OPENBLAS_NUM_THREADS=1 python3 audit_search.py smoke stress-late stress-frames smoke-b8 >audit-acceptance-final.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 audit_search.py full-b8-r0 full-b8-r1 full-b1-r0 full-b1-r1 >audit-formal.log 2>&1
python3 audit_events.py smoke stress-late stress-frames smoke-b8 full-b8-r0 full-b8-r1 full-b1-r0 full-b1-r1 >audit-events.log 2>&1
python3 collect_provenance.py >provenance.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
s=json.load(open('summary.json'));assert s['all_mean_recall_ge_95']
a=[json.loads(x) for x in open('guard.jsonl')];assert all(not x['foreign'] for x in a)
r=json.load(open('audit-full-b8-r0-full-b8-r1-full-b1-r0-full-b1-r1.json'));assert r['CPU_replay_pass'] and len(r['cases'])==256
Path('CHECKED.json').write_text(json.dumps(dict(formal_searches=512,nonblocking_CPU_replays=256,all_mean_recall_ge_95=True,GPU_guard_samples=len(a),foreign_GPU_processes=0),indent=2))
PY
