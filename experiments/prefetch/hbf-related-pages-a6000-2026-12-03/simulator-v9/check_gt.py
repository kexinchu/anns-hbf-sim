"""Independent exhaustive FP32 GEMM + FP64 candidate rerank, validation only."""
import json
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision('highest')
qids=list(range(80,88))+list(range(112,144))
qs=np.fromfile(P/'queries.f32',np.float32).reshape(-1,200)
gt=np.fromfile(P/'gt.u32',np.uint32).reshape(-1,10)
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype=np.float32,mode='r',shape=(25000000,200))
q=torch.tensor(qs[qids],device='cuda');best=torch.full((len(qids),20),-torch.inf,device='cuda');ids=torch.zeros_like(best,dtype=torch.int64)
for start in range(0,10000000,250000):
 batch=torch.tensor(np.array(x[start:start+250000]),device='cuda');v,i=torch.topk(q@batch.T,20,dim=1)
 vv=torch.cat([best,v],1);ii=torch.cat([ids,i+start],1);best,j=torch.topk(vv,20,dim=1);ids=torch.gather(ii,1,j)
idx=ids.cpu().numpy();out=[]
for j,qi in enumerate(qids):
 ss=np.asarray(x[idx[j]],dtype=np.float64)@qs[qi].astype(np.float64);rank=np.lexsort((idx[j],-ss));answer=idx[j][rank[:10]]
 assert set(answer)==set(gt[qi]),(qi,answer,gt[qi])
 out.append(dict(query=qi,top10_set_equal=True,fp64_gap_10_11=float(ss[rank[9]]-ss[rank[10]])))
(P/'ground_truth_audit.json').write_text(json.dumps(dict(queries=out,N=10000000,TF32=False,method='exhaustive FP32 GEMM, top20 FP64 rerank'),indent=2))
print('GROUND TRUTH PASS',len(out),'minimum gap',min(r['fp64_gap_10_11'] for r in out))
