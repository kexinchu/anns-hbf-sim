import os,time,json,numpy as np,faiss
from pathlib import Path
N=10000000;D=200
q=np.fromfile('queries.f32',np.float32).reshape(-1,D)[5000:5064].copy();x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,D))
r=faiss.StandardGpuResources();r.setTempMemory(256*1024**2);cfg=faiss.GpuIndexFlatConfig();cfg.useFloat16=False;cfg.device=0
bestd=np.full((64,10),-np.inf,np.float32);besti=np.full((64,10),-1,np.int64)
for lo in range(0,N,1000000):
 ix=faiss.GpuIndexFlatIP(r,D,cfg);ix.add(np.asarray(x[lo:lo+1000000]));ds,ids=ix.search(q,10);ids+=lo
 d=np.concatenate([bestd,ds],axis=1);i=np.concatenate([besti,ids],axis=1);s=np.argsort(-d,axis=1,kind='stable')[:,:10];bestd=np.take_along_axis(d,s,axis=1);besti=np.take_along_axis(i,s,axis=1);del ix;print('GT',lo+1000000,flush=True)
besti.astype(np.uint32).tofile('gt.u32');np.savez('ground_truth.npz',ids=besti,scores=bestd,query_ids=np.arange(5000,5064));Path('GT_PROVENANCE.json').write_text(json.dumps({'method':'exhaustive Faiss GpuIndexFlatIP, FP32, 10 shards of 1M, exact top10 merge','N':N,'D':D,'queries':[5000,5064],'GPU':'RTX A6000 GPU1; CUDA_VISIBLE_DEVICES guard'},indent=2))
