"""Remote-only sequential calibration; never launches independent test queries."""
import json,os,socket,subprocess
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');src=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge')
first=json.loads((r/'trained-cal-code-heavy-001/summary.json').read_text());assert first['complete']
out=r/'trained-cal-sequence-001';out.mkdir(exist_ok=False)
configs=[('nav_heavy',128,1408,0),('navigation_balanced',768,768,0),('balanced',512,512,512),('raw_heavy',128,128,1280),('joint_ordinary_greedy',1536,0,0)]
results=[]
for arm,c,g,raw in configs:
 dest=r/('trained-cal-'+arm+'-001')
 cmd=[str(r/'cuvs2610/bin/python'),'-u',str(src/'serve_endpoint.py'),'--out',str(dest),'--graph',str(r/'native-build-001/graph32'),'--pq',str(r/'native-pq128-001/pq128'),'--codes-mib',str(c),'--graph-mib',str(g),'--raw-mib',str(raw),'--K','1024','--R','1024','--L','2048','--width','4','--feed','vector','--reps','3','--placement-manifest',str(r/'lfu-pq128-l2048-001/manifest.json'),'--arm',arm,'--mode','calibrate']
 print(json.dumps(dict(start=arm,command=cmd)),flush=True)
 with (out/(arm+'.log')).open('w') as f:ret=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 summary=json.loads((dest/'summary.json').read_text()) if (dest/'summary.json').exists() else {}
 results.append(dict(arm=arm,returncode=ret,complete=summary.get('complete',False),eligible=summary.get('eligible',False),quality=summary.get('quality'),path=str(dest)))
 (out/'progress.json').write_text(json.dumps(results,indent=2));print(json.dumps(results[-1]),flush=True)
 if ret or not summary.get('complete'):raise RuntimeError('Calibration runtime/gate failed; preserve run and inspect before continuing')
(out/'complete.json').write_text(json.dumps(results,indent=2))
