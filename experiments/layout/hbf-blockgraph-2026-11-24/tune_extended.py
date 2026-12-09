import json,numpy as np
from pathlib import Path
import search as s
P=Path(__file__).resolve().parent;q=np.load(P/'queries.npy');gt=np.load(P/'gt.npz')['ids'];s.run(q[:8],L=32,mode='blockpq',r=1);rows=[]
for mode,L,W,r in [('blockpq',1024,8,1),('blockpq',2048,8,1),('blockpq',3072,8,1),('page',128,8,1),('page',256,8,1),('vector',256,8,1),('vector',512,8,1)]:
 rr=[]
 for lo in range(0,512,64):
  a,z=s.run(q[lo:lo+64],L=L,W=W,mode=mode,r=r);z['recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,gt[lo:lo+64])]))
  z['start']=lo;rr.append(z)
 row=dict(mode=mode,L=L,W=W,r=r,recall=float(np.mean([x['recall'] for x in rr])),miss_pages_per_query=sum(x['miss_pages'] for x in rr)/512,rounds=float(np.mean([y for x in rr for y in x['rounds']])),gpu_distance_ms=sum(x['gpu_distance_ms'] for x in rr),wall_ms=sum(x['wall_ms'] for x in rr),records=rr);rows.append(row);(P/'tune_extended512.json').write_text(json.dumps(rows));print({k:v for k,v in row.items() if k!='records'},flush=True)
print('EXTENDED COMPLETE',flush=True)
