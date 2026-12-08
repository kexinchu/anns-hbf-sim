from pathlib import Path
import numpy as np,json
R=Path(__file__).resolve().parent;D=R/'data';O=R/'refine_inputs';O.mkdir(exist_ok=True)
m=json.loads((D/'manifest.json').read_text());x=np.memmap(m['base'],dtype='<f4',mode='r',offset=8,shape=(10000000,96))
q=np.load(D/'validation_queries.npz')['queries'];np.save(O/'queries.npy',q)
for prefix in ('gpu_pq24_validation','gpu_n16384_p128_r64','gpu_n16384_p64_r256'):
 for b in (1,32,128):
  src=D/(prefix+'_b'+str(b)+'_candidates.npz')
  if not src.exists():continue
  ids=np.load(src)['ids'];np.save(O/(prefix+'_b'+str(b)+'_vectors.npy'),x[ids]);np.save(O/(prefix+'_b'+str(b)+'_ids.npy'),ids)
  print(prefix,b,flush=True)
