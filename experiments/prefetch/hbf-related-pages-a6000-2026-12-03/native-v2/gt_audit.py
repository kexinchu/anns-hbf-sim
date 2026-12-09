import json,numpy as np,cupy as cp
from pathlib import Path
p=Path(__file__).resolve().parent
rr=[]
with (p/'runs.jsonl').open() as f:
 for line in f:
  r=json.loads(line)
  if r['rep']==0 and r['tile']==0 and r['beam']==512 and r['width']==64 and r['extra']==0:rr.append((r['recall'],r['query']))
chosen=sorted(rr)[:4];x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',mode='r',dtype='f4',shape=(25000000,200));dx=cp.asarray(x[:10000000]);q=np.fromfile(p/'queries.f32',dtype='f4').reshape(176,200);gt=np.fromfile(p/'gt.u32',dtype='u4').reshape(176,10);out=[]
for recall,qi in chosen:
 scores=dx@cp.asarray(q[qi]);ids=cp.argpartition(scores,-100)[-100:];ss=scores[ids].get();ii=ids.get();take=np.lexsort((ii,-ss))[:10];exact=ii[take].tolist();truth=list(map(int,gt[qi]));out.append(dict(query=qi,search_recall=recall,query_norm=float(np.linalg.norm(q[qi])),brute_force_ids=exact,gt_ids=truth,gt_overlap=len(set(exact)&set(truth))/10,gt_scores=scores[cp.asarray(gt[qi])].get().tolist(),exact_scores=ss[take].tolist()))
(p/'gt_audit.json').write_text(json.dumps(out,indent=2));print(out)
