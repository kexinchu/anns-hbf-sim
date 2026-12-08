"""Retry only the training stage after its prelaunch interval-contract rejection."""
import json,socket,subprocess,sys,time
import run_validate as v
assert socket.gethostname().split('.')[0]=='cloudsys02'
native=v.ROOT/'native';ledger=native/'training-retry-watch-002';ledger.mkdir(exist_ok=False)
uuid=v.device(1);quiet=None
with (ledger/'idle_guard.jsonl').open('w') as f:
 while True:
  busy=[r for r in v.contexts() if r['uuid']==uuid];now=time.monotonic()
  if busy:quiet=None
  elif quiet is None:quiet=now
  f.write(json.dumps(dict(time=time.time(),busy=busy,quiet_seconds=0 if quiet is None else now-quiet))+'\n');f.flush()
  if quiet is not None and now-quiet>=60:break
  time.sleep(5)
cmd=[sys.executable,str(native/'refresh_training.py'),'--out',str(native/'training-frontier-002'),'--semantic-report',str(native/'semantic-frontier-001/semantic_audit.json'),'--old-paths',str(v.ROOT/'rankings/train_paths.npz')]
print('START training',flush=True)
with (ledger/'training.log').open('w') as f:p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
(ledger/'status.json').write_text(json.dumps(dict(command=cmd,exit_code=p.returncode,time=time.time())))
print('END training exit='+str(p.returncode),flush=True);sys.exit(p.returncode)
