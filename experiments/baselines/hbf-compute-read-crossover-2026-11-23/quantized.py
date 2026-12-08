import sys,json,time,gc,struct
from pathlib import Path
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
P=Path('/home/kec23008/hbf-compute-read-crossover-2026-11-23');R=Path('/home/kec23008/hbf-existing-baselines-2026-11-19')
up=rmm.mr.CudaMemoryResource();lim=rmm.mr.LimitingResourceAdaptor(up,1900*1024**2);pool=rmm.mr.PoolMemoryResource(lim,initial_pool_size=1300*1024**2,maximum_pool_size=1900*1024**2);stats=rmm.mr.StatisticsResourceAdaptor(pool);rmm.mr.set_current_device_resource(stats);cp.cuda.set_allocator(rmm_cupy_allocator)
idx=ivf_pq.load(str(R/'cuvs_pq100.bin'));data=np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/queries4096.npz');q=data['queries'];gt=data['gt'];x=np.array(np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',dtype='<f4',offset=8,mode='r',shape=(10000000,200)),copy=True)
ker=cp.RawKernel('extern "C" __global__ void dot(const float* X,const float* q,float* out,int K){int lane=threadIdx.x%32;int i=blockIdx.x*4+threadIdx.x/32;if(i>=K)return;float v=0;for(int j=lane;j<200;j+=32)v=fmaf(X[((long)blockIdx.y*K+i)*200+j],q[blockIdx.y*200+j],v);for(int z=16;z;z/=2)v+=__shfl_down_sync(0xffffffff,v,z);if(lane==0)out[(long)blockIdx.y*K+i]=-v;}','dot')
rows=[]
for B in [128,256,512,2048]:
 for probes,width in [(256,128),(512,128)]:
  try:
   par=ivf_pq.SearchParams(n_probes=probes,lut_dtype=np.float16,internal_distance_dtype=np.float32)
   for rep in range(4):
    answers=[]
    for lo in range(0,4096,B):
     start=time.perf_counter_ns();dq=cp.asarray(q[lo:lo+B]);sc,di=ivf_pq.search(par,idx,dq,width);ids=cp.asnumpy(di);mid=time.perf_counter_ns()
     raw=np.ascontiguousarray(x[ids]);dx=cp.asarray(raw);ds=cp.empty(ids.shape,cp.float32);ker(((width+3)//4,B),(128,),(dx,dq,ds,width));ix=cp.argpartition(ds,9,axis=1)[:,:10];ans=np.take_along_axis(ids,cp.asnumpy(ix),axis=1);end=time.perf_counter_ns();answers.append(ans)
     # Exact page count for the declared row-major 800-byte vector layout, including straddles.
     flat=np.unique(ids);pages=np.unique(np.r_[flat*800//4096,(flat*800+799)//4096]);rows.append(dict(batch=B,probe=probes,width=width,rep=rep,offset=lo,wall_ms=(end-start)/1e6,producer_ms=(mid-start)/1e6,rerank_ms=(end-mid)/1e6,cold_page_bytes=int(len(pages)*4096),peak_live=int(stats.allocation_counts.peak_bytes),device_used=int(cp.cuda.runtime.memGetInfo()[1]-cp.cuda.runtime.memGetInfo()[0])))
     del dq,sc,di,dx,ds,ix,raw
    aa=np.concatenate(answers);rr=np.array([len(set(a)&set(b))/10 for a,b in zip(aa,gt)]);np.save(P/f'pq_B{B}_p{probes}_answers.npy',aa)
    print(B,probes,rep,'ms',np.mean([r['wall_ms'] for r in rows if r['batch']==B and r['probe']==probes and r['rep']==rep]),'recall',rr.mean(),'good',np.mean(rr>=.9),flush=True)
    P.joinpath('pq_results.json').write_text(json.dumps(rows,indent=2))
  except Exception as e:print('CONFIG_FAILED',B,probes,repr(e),flush=True)
print('COMPLETE',flush=True)
