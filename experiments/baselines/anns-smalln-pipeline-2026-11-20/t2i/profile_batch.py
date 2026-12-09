"""CPU-only orchestrator; CUPTI collector intentionally allows one capture/process."""
from pathlib import Path
import json,subprocess,sys,os
p=Path(__file__).parent;c=json.loads((p/'frozen.json').read_text());selected=json.loads((p/'pipeline.json').read_text())['selected'];jobs=[]
for B in (128,1024):
 for label in ('grouped_fast',c[str(B)]['cublas'],c[str(B)]['old_fused'],'cut_sep','cut_fused'):jobs.append((B,label,'query',1,1))
 for policy,best in selected[str(B)].items():
  for ns in (1,2):jobs.append((B,best['label'],policy,best['parts'],ns))
for B,label,policy,parts,ns in jobs:
 name=f'profile_{label}_{B}_{policy}_{parts}_{ns}.log'
 with (p/name).open('w') as f:
  subprocess.run([sys.executable,'-u',str(p/'bench.py'),'--phase','profile','--method',label,'--batch',str(B),'--policy',policy,'--parts',str(parts),'--streams',str(ns)],stdout=f,stderr=subprocess.STDOUT,check=True,env=os.environ.copy())
 print('PROFILE_CHILD_COMPLETE',name,flush=True)
print('PROFILE_BATCH_COMPLETE',flush=True)
