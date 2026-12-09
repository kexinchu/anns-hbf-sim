import json,time,numpy as np
from pathlib import Path
import search as s
P=Path(__file__).resolve().parent;q=np.load(P/'queries.npy');gt=np.load(P/'gt.npz')['ids'];out=[]
for mode,L,r in [('vector',128,1),('page',128,1),('block',128,4)]:
 t=time.time();a,z=s.run(q[:8],L=L,W=4,mode=mode,r=r,trace=True);z['recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,gt[:8])]));out.append(z);print(mode,z['recall'],z['miss_pages'],np.mean(z['rounds']),z['wall_ms'],z['gpu_distance_ms'],time.time()-t,flush=True);(P/'smoke.json').write_text(json.dumps(out))
print('SMOKE COMPLETE',flush=True)
