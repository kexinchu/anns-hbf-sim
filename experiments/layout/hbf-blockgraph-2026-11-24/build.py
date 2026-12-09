import os,socket,time,json,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp,faiss
from cuvs.neighbors import cagra
from cuvs.common import Resources
P=Path(__file__).resolve().parent;N=10_000_000;D=200
base=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,D))[:N]
t=time.monotonic();res=Resources();x=cp.asarray(base);print('BUILD START',flush=True)
idx=cagra.build(cagra.IndexParams(metric='inner_product',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20),x,resources=res);res.sync()
g=cp.asnumpy(cp.asarray(idx.graph));g.tofile(P/'graph.u32');print('GRAPH BUILT',time.monotonic()-t,flush=True)
cagra.save(str(P/'cagra.idx'),idx,include_dataset=False)
# Actual BF16 rounded values, preserving FP32 accumulation semantics in later scoring.
bf=np.memmap('/dev/shm/hbf_block10m.bf16',dtype='u2',mode='w+',shape=(N,D))
for lo in range(0,N,100000):
 v=np.array(base[lo:lo+100000],copy=True).view('u4');bf[lo:lo+len(v)]=((v+0x7fff+((v>>16)&1))>>16).astype('u2')
bf.flush()
qfile='/home/kec23008/ANNS-Data/Text2Image10M/query.test.8M.fbin';q=np.array(np.memmap(qfile,dtype='f4',mode='r',offset=8,shape=(8_000_000,D))[20000:24608],copy=True);np.save(P/'queries.npy',q)
# Held-out validation512 and test4096; no training on these queries.
del idx,x;cp.get_default_memory_pool().free_all_blocks();fr=faiss.StandardGpuResources();fr.setTempMemory(256*1024**2)
bestd=np.full((len(q),10),-np.inf,'f4');besti=np.full((len(q),10),-1,'i8')
for lo in range(0,N,1000000):
 flat=faiss.GpuIndexFlatIP(fr,D);flat.add(np.ascontiguousarray(base[lo:lo+1000000]));dd=[];ii=[]
 for a in range(0,len(q),256):
  ds,ids=flat.search(q[a:a+256],10);dd.append(ds);ii.append(ids+lo)
 ds=np.concatenate([bestd,np.concatenate(dd)],axis=1);ids=np.concatenate([besti,np.concatenate(ii)],axis=1);order=np.argsort(-ds,axis=1)[:,:10];bestd=np.take_along_axis(ds,order,axis=1);besti=np.take_along_axis(ids,order,axis=1);del flat;print('GT',lo+1000000,flush=True)
np.savez(P/'gt.npz',ids=besti,scores=bestd)
(P/'build_complete.json').write_text(json.dumps(dict(N=N,D=D,degree=64,metric='inner_product',base='/dev/shm/hbf_gemm25m_base.f32',bf16='/dev/shm/hbf_block10m.bf16',graph_sha256=hashlib.sha256(g.tobytes()).hexdigest(),validation=[0,512],test=[512,4608],query_source=qfile,query_rows=[20000,24608],build_and_gt_seconds=time.monotonic()-t,cuvs='runtime version recorded separately'),indent=2));print('BUILD COMPLETE',flush=True)
