import os,socket,time,json,hashlib,gc
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp,faiss
P=Path(__file__).resolve().parent;BASE=P.parent
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
source=json.loads((P/'data_source.json').read_text());N=source['rows'];D=200
base=np.memmap(source['file'],dtype='f4',mode='r',shape=(N,D));old=np.load(BASE/'hbf-cutlass-2026-11-19/test2048.npz');centroids=old['centroids'];qd=np.load(BASE/'hbf-cuvs-batch-2026-11-20/queries4096.npz');queries=qd['queries'].copy()
res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);cfg=faiss.GpuIndexFlatConfig();cfg.device=0;cfg.useFloat16=False
coarse=faiss.GpuIndexFlatIP(res,D,cfg);coarse.add(centroids)
if not (P/'index.npz').exists():
 labels=np.empty(N,'i4')
 for lo in range(0,N,100000):
  x=np.ascontiguousarray(base[lo:lo+100000]);_,i=coarse.search(x,1);labels[lo:lo+len(x)]=i[:,0]
  if lo%1000000==0:print('ASSIGN',lo,flush=True)
 ids=np.argsort(labels,kind='stable').astype('i8');sizes=np.bincount(labels,minlength=4096).astype('i8');offsets=np.r_[0,np.cumsum(sizes)[:-1]].astype('i8')
 np.savez(P/'index.npz',ids=ids,sizes=sizes,offsets=offsets,centroids=centroids,queries=queries)
 packed=np.memmap('/dev/shm/hbf_gemm25m_packed.f32',dtype='f4',mode='w+',shape=(N+512,D))
 for lo in range(0,N,100000):packed[lo:lo+100000]=base[ids[lo:lo+100000]]
 packed[N:]=0;packed.flush();print('PACKED',flush=True)
if not (P/'gt25m.npz').exists():
 bestd=np.full((len(queries),10),-np.inf,'f4');besti=np.full((len(queries),10),-1,'i8')
 for lo in range(0,N,1000000):
  index=faiss.GpuIndexFlatIP(res,D,cfg);index.add(np.ascontiguousarray(base[lo:lo+1000000]));dd=[];ii=[]
  for qlo in range(0,len(queries),256):
   d,i=index.search(queries[qlo:qlo+256],10);dd.append(d);ii.append(i+lo)
  d=np.concatenate([bestd,np.concatenate(dd)],axis=1);i=np.concatenate([besti,np.concatenate(ii)],axis=1);order=np.argsort(-d,axis=1,kind='stable')[:,:10];bestd=np.take_along_axis(d,order,axis=1);besti=np.take_along_axis(i,order,axis=1);del index;gc.collect();print('GROUND_TRUTH',lo+1000000,flush=True)
 np.savez(P/'gt25m.npz',ids=besti,scores=bestd)
manifest=dict(data=source,index='Original frozen IVF4096 centroids, fresh membership for official first25M',N=N,D=D,nprobe=256,queries=4096,metric='inner_product',packed='/dev/shm/hbf_gemm25m_packed.f32',gt='Exact FP32 Faiss flat on25 disjoint1M chunks; global top10 merge; no1B groundtruth reused',input_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [P/'index.npz',P/'gt25m.npz']})
(P/'prepare_complete.json').write_text(json.dumps(manifest,indent=2));print('PREPARE COMPLETE',flush=True)
