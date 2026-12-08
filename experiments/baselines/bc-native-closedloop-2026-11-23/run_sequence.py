#!/usr/bin/env python3
import argparse,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--queue',type=Path,required=True);a=p.parse_args()
for job in json.loads(a.queue.read_text()):
 print(json.dumps(dict(event='start',job=job,time_ns=time.time_ns())),flush=True)
 rc=subprocess.run([sys.executable,str(a.root/'run_matrix.py'),'--matrix',str(a.root/job['matrix']),'--root',str(a.root),'--output',str(a.root/job['output'])]).returncode
 print(json.dumps(dict(event='end',job=job,exit_code=rc,time_ns=time.time_ns())),flush=True)
 if rc:raise SystemExit(rc)
