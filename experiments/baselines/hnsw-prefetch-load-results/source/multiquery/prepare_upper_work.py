"""Record actual upper-graph distance-work counts; no latency/configuration selection."""
import socket,sys,json,hashlib
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(R))
import build_traces as B
out={'host':socket.gethostname(),'scope':'HBM-resident upper navigation distance stages. Original L0 initial distance is already known and removed to avoid double charge. No HBF requests or PQ predictor in prefix.','splits':{}}
for split in ['validation','confirmation527']:
 ids=np.load(R/f'{split}_query_ids.npy');vecs=np.load(R/f'{split}_queries.npy');rows=[]
 for qid,v in zip(ids,vecs):
  top=B.graph.entry_point;td=float(B.distance(v,[top])[0]);counts=[1]
  for level in range(B.graph.max_level,0,-1):
   while True:
    adj=B.neighbors[B.offsets[top]+B.levels[level]:B.offsets[top]+B.levels[level+1]];adj=adj[adj>=0]
    if not len(adj):break
    counts.append(len(adj));ds=B.distance(v,adj);pos=int(np.argmin(ds))
    if ds[pos]>=td:break
    top=int(adj[pos]);td=float(ds[pos])
  assert B.upper[top] and max(counts)<=32
  rows.append(dict(query_id=int(qid),distance_counts=counts,final_entry=int(top),final_distance=td))
 out['splits'][split]={'rows':rows,'query_ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),'mean_stages':float(np.mean([len(r['distance_counts']) for r in rows])),'mean_scored_vectors':float(np.mean([sum(r['distance_counts']) for r in rows]))}
out['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(D/'upper_work_counts.json').write_text(json.dumps(out))
print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in out['splits'].items()},indent=2))
