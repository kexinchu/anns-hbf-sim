"""Root-authorized remote GPU1 sequence; exits on failed gate, no automatic retries."""
import json,os,socket,subprocess,sys,time
from pathlib import Path
import run_validate as v
assert socket.gethostname().split('.')[0]=='cloudsys02'
root=v.ROOT;native=root/'native';ledger=native/'unique-sequence-001';ledger.mkdir(exist_ok=False)
uuid=v.device(1);quiet=None
with (ledger/'idle_guard.jsonl').open('w') as log:
 while True:
  rows=v.contexts();busy=[x for x in rows if x['uuid']==uuid];now=time.monotonic()
  if busy:quiet=None
  elif quiet is None:quiet=now
  log.write(json.dumps(dict(time=time.time(),busy=busy,quiet_seconds=0 if quiet is None else now-quiet))+'\n');log.flush()
  if quiet is not None and now-quiet>=60:break
  time.sleep(5)
py=sys.executable
stages=[('semantic',[py,str(native/'run_validate.py'),'--mode','semantic','--out',str(native/'semantic-unique-001'),'--hot',str(root/'rankings/frequency.u32'),'--critical',str(root/'rankings/frequency.u32'),'--page',str(root/'rankings/frequency_onehop.u32'),'--semantic-nodes','16384']),('pivot',[py,str(native/'validate_pivot.py'),'--out',str(native/'pivot-semantic-unique-001'),'--pivot',str(root/'pivot/pivot_100000')]),('training',[py,str(native/'refresh_training.py'),'--out',str(native/'training-unique-001'),'--semantic-report',str(native/'semantic-unique-001/semantic_audit.json'),'--old-paths',str(native/'training-frontier-002/train_paths.npz')])]
stages.append(('pivot_training',[py,str(native/'refresh_pivot_training.py'),'--out',str(native/'pivot-training-unique-001'),'--pivot',str(root/'pivot/pivot_100000'),'--semantic-report',str(native/'semantic-unique-001/semantic_audit.json'),'--pivot-semantic-report',str(native/'pivot-semantic-unique-001/pivot_semantic_audit.json')]))
for name,cmd in stages:
 if any(x['uuid']==uuid for x in v.contexts()):raise RuntimeError('Foreign GPU1 context before stage; no stage launched')
 print('START '+name,flush=True)
 with (ledger/(name+'.log')).open('w') as log:p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 (ledger/(name+'.status.json')).write_text(json.dumps(dict(command=cmd,exit_code=p.returncode,time=time.time())))
 print('END '+name+' exit='+str(p.returncode),flush=True)
 if p.returncode:sys.exit(p.returncode)
(ledger/'complete.json').write_text(json.dumps(dict(complete=True,time=time.time())))
