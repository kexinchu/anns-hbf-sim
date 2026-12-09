import argparse,json,struct,time,gc
from pathlib import Path
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','validation','test']);p.add_argument('pq_dim',type=int);p.add_argument('--nprobe',type=int);p.add_argument('--width',type=int);p.add_argument('--lut',default='float32');a=p.parse_args()
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs');base=Path('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin');n,d=struct.unpack('<II',base.open('rb').read(8))
cap=(32 if a.phase=='build' else 2)*1024**3-(0 if a.phase=='build' else 64*1024**2)
up=rmm.mr.CudaMemoryResource();lim=rmm.mr.LimitingResourceAdaptor(up,cap);stats=rmm.mr.StatisticsResourceAdaptor(lim);rmm.mr.set_current_device_resource(stats);cp.cuda.set_allocator(rmm_cupy_allocator)
indexfile=f'cuvs_pq{a.pq_dim}.bin'
if a.phase=='build':
 x=np.array(np.memmap(base,dtype='<f4',offset=8,mode='r',shape=(n,d)),copy=True)
 params=ivf_pq.IndexParams(n_lists=4096,metric='inner_product',pq_dim=a.pq_dim,pq_bits=8,kmeans_n_iters=20,kmeans_trainset_fraction=.1048576,conservative_memory_allocation=True)
 t=time.perf_counter();idx=ivf_pq.build(params,x);ivf_pq.save(indexfile,idx);print('BUILD_DONE',a.pq_dim,time.perf_counter()-t,stats.allocation_counts,flush=True)
else:
 idx=ivf_pq.load(indexfile);q=np.load(R/(a.phase+'_queries.npz'))['queries'];gt=np.load(R/(a.phase+'_gt.npz'))['ids'][:,:10]
 # Width 10 is compressed-only search. Width 1024 includes actual raw gather + FP32 rerank.
 grid=[(p,w,l) for p in [64,128,256,512,1024] for w in [10,32,128,1024] for l in ['float32','float16']] if a.phase=='validation' else [(a.nprobe,a.width,a.lut)]
 x=np.array(np.memmap(base,dtype='<f4',offset=8,mode='r',shape=(n,d)),copy=True) if any(w>10 for p,w,l in grid) else None
 # Same candidate-wise FP32 dot as prior rerank, independent of quantizer.
 ker=cp.RawKernel('extern "C" __global__ void dot(const float* X,const float* q,float* out,int K){int lane=threadIdx.x%32;int i=blockIdx.x*4+threadIdx.x/32;if(i>=K)return;float v=0;for(int j=lane;j<200;j+=32)v=fmaf(X[((long)blockIdx.y*K+i)*200+j],q[blockIdx.y*200+j],v);for(int z=16;z;z/=2)v+=__shfl_down_sync(0xffffffff,v,z);if(lane==0)out[(long)blockIdx.y*K+i]=-v;}','dot')
 rows=[]
 for nprobe,width,lut in grid:
  try:
   par=ivf_pq.SearchParams(n_probes=nprobe,lut_dtype=getattr(np,lut),internal_distance_dtype=np.float32)
   times=[];producer=[];outs=[]
   for rep in range(4):
    out=[]
    for lo in range(0,len(q),128):
     start=time.perf_counter_ns();dq=cp.asarray(q[lo:lo+128]);scores,di=ivf_pq.search(par,idx,dq,width);ids=cp.asnumpy(di);mid=time.perf_counter_ns()
     if width>10:
      raw=np.ascontiguousarray(x[ids]);dx=cp.asarray(raw);ds=cp.empty(ids.shape,cp.float32);ker(((width+3)//4,128),(128,),(dx,dq,ds,width));ix=cp.argpartition(ds,9,axis=1)[:,:10];ans=np.take_along_axis(ids,cp.asnumpy(ix),axis=1)
     else:ans=ids
     end=time.perf_counter_ns();out.append(ans)
     if rep:times.append((end-start)/1000);producer.append((mid-start)/1000)
    if rep==3:outs=np.concatenate(out)
   recall=np.array([len(set(v)&set(g))/10 for v,g in zip(outs,gt)]);counts=stats.allocation_counts
   row=dict(pq_dim=a.pq_dim,nprobe=nprobe,width=width,lut=lut,mean_us=float(np.mean(times)),producer_us=float(np.mean(producer)),recall=float(recall.mean()),good_fraction=float((recall>=.9).mean()),qualified=bool(recall.mean()>=.95 and (recall>=.9).mean()>=.9),memory=str(counts),times=times)
   rows.append(row);print(json.dumps(row),flush=True)
   Path(f'cuvs_{a.phase}_pq{a.pq_dim}.json').write_text(json.dumps(rows,indent=2))
  except Exception as e:
   rows.append(dict(pq_dim=a.pq_dim,nprobe=nprobe,width=width,lut=lut,qualified=False,error=str(e)))
   print('CONFIG_FAILED',nprobe,width,lut,str(e),flush=True)
  for name in ['dq','scores','di','dx','ds','ix','raw']:
   globals().pop(name,None)
  gc.collect()
  Path(f'cuvs_{a.phase}_pq{a.pq_dim}.json').write_text(json.dumps(rows,indent=2))
