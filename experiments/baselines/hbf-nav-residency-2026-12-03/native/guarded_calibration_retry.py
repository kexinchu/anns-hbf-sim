"""Repeat a prelaunch-blocked calibration in a fresh directory with identical parameters."""
import json,socket,subprocess,sys,time
from pathlib import Path
import run_validate as v
assert socket.gethostname().split('.')[0]=='cloudsys02'
native=v.ROOT/'native';ledger=native/'calibration-watch-002';ledger.mkdir(exist_ok=False)
uuid=v.device(1);quiet=None
with (ledger/'idle_guard.jsonl').open('w') as f:
 while True:
  busy=[r for r in v.contexts() if r['uuid']==uuid];now=time.monotonic()
  if busy:quiet=None
  elif quiet is None:quiet=now
  f.write(json.dumps(dict(time=time.time(),busy=busy,quiet_seconds=0 if quiet is None else now-quiet))+'\n');f.flush()
  if quiet is not None and now-quiet>=60:break
  time.sleep(5)
args=json.loads((native/'calibration-unique-001/protocol.json').read_text())['arguments'];args['out']=str(native/'calibration-unique-002')
cmd=[sys.executable,str(native/'run_validate.py')]
for k,val in args.items():
 if val is not None:cmd.extend(['--'+k.replace('_','-'),str(val)])
(ledger/'command.json').write_text(json.dumps(cmd,indent=2));print('START calibration',flush=True)
with (ledger/'calibration.log').open('w') as f:p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
(ledger/'status.json').write_text(json.dumps(dict(exit_code=p.returncode,time=time.time())));print('END calibration exit='+str(p.returncode),flush=True);sys.exit(p.returncode)
