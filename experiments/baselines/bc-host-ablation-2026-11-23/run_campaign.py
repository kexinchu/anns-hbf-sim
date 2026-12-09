#!/usr/bin/env python3
"""Serial monitored native runs; immutable per-case output and raw driver logs."""
import argparse,hashlib,json,random,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--matrix',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
assert not a.out.exists();a.out.mkdir(parents=True)
cases=json.loads(a.matrix.read_text());(a.out/'matrix.json').write_text(json.dumps(cases,indent=2))
rows=[]
for i,c in enumerate(cases):
 dest=a.out/c['name'];cmd=[sys.executable,*c['args'],'--output',str(dest)]
 log=a.out/(c['name']+'.driver.log')
 start=time.time()
 with log.open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 summary=json.loads((dest/'summary.json').read_text()) if (dest/'summary.json').exists() else None
 run=json.loads((dest/'run.json').read_text()) if (dest/'run.json').exists() else None
 rows.append(dict(name=c['name'],config=c,returncode=r.returncode,wall_seconds=time.time()-start,summary=summary,run=run))
 (a.out/'progress.json').write_text(json.dumps(dict(done=i+1,total=len(cases),last=c['name'],rc=r.returncode)))
 (a.out/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(i+1,len(cases),c['name'],r.returncode,flush=True)
(a.out/'complete.json').write_text(json.dumps(dict(cases=len(rows),failed=sum(r['returncode']!=0 for r in rows),matrix_sha256=hashlib.sha256(a.matrix.read_bytes()).hexdigest())))
