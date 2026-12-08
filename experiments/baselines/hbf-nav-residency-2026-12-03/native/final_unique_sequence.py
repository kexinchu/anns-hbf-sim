"""Root-authorized frozen independent test and separate diagnostics; no retuning."""
import json,socket,subprocess,sys,time
from pathlib import Path
import run_validate as v
assert socket.gethostname().split('.')[0]=='cloudsys02'
native=v.ROOT/'native';ledger=native/'final-sequence-unique-001';ledger.mkdir(exist_ok=False)
for phase,name in [('time','final-unique-001'),('trace','final-trace-unique-001'),('events','final-events-unique-001')]:
 cmd=[sys.executable,str(native/'run_final.py'),'--calibration',str(native/'calibration-unique-002'),'--out',str(native/name),'--gt',str(v.ROOT/'native-control/exact_l2_ids_8704.npy'),'--phase',phase]
 print('START '+phase,flush=True)
 with (ledger/(phase+'.log')).open('w') as f:p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 (ledger/(phase+'.status.json')).write_text(json.dumps(dict(command=cmd,exit_code=p.returncode,time=time.time())))
 print('END '+phase+' exit='+str(p.returncode),flush=True)
 if p.returncode:sys.exit(p.returncode)
(ledger/'complete.json').write_text(json.dumps(dict(complete=True,time=time.time())))
