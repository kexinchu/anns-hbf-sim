import os,time,json,struct,hashlib
from pathlib import Path
import numpy as np,cupy as cp,faiss
from list_kernels import LIST_SRC
from blas import gemm,set_stream
assert os.environ.get('NVIDIA_TF32_OVERRIDE')=='0'
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');faiss.omp_set_num_threads(8)
q=np.load(R/'refine_inputs/test_queries.npz')['queries'];gt=np.load(R/'refine_inputs/test_gt.npz')['ids']
idx=faiss.read_index(str(R/'refine_inputs/ivf4096_pq40.faiss'));_,routes=idx.quantizer.search(q,256)
sizes=np.array([idx.invlists.list_size(i) for i in range(idx.nlist)],dtype=np.int64);offsets=np.r_[0,np.cumsum(sizes)]
allids=np.concatenate([faiss.rev_swig_ptr(idx.invlists.get_ids(i),int(sizes[i])).copy() for i in range(idx.nlist)])
x=np.array(np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',mode='r',dtype='<f4',offset=8,shape=(10000000,200)),copy=True)
print('raw loaded',flush=True)
packed=x[allids];del x
dx=cp.asarray(packed);did=cp.asarray(allids)
print('packed resident',flush=True)
mod=cp.RawModule(code=LIST_SRC,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
scan=mod.get_function('scan_tiles');sel=mod.get_function('select_tiles');merge=mod.get_function('merge10')
rows=[];quality=[]
# All three methods below use raw FP32 values and identical stored IVF membership.
# The custom methods share exactly the CPU-quantizer routes, q-list pairs and local/final selectors.
for B in (128,1024):
 for lo in range(0,1024,B):
  t=time.perf_counter();tasks=[];dest=np.zeros((B,256),np.int64);qoff=[0]
  for r,ls in enumerate(routes[lo:lo+B]):
   for p,l in enumerate(ls):
    dest[r,p]=len(tasks)*10
    for start in range(0,int(sizes[l]),1024):tasks.append((r,int(offsets[l])+start,min(1024,int(sizes[l])-start),len(tasks)*10))
   qoff.append(len(tasks)*10)
  groups=[]
  for l in np.unique(routes[lo:lo+B]):
   rr,pp=np.where(routes[lo:lo+B]==l);groups.append((int(l),rr,dest[rr,pp]))
  planning_us=(time.perf_counter()-t)*1e6
  dq=cp.asarray(q[lo:lo+B]);dtasks=cp.asarray(np.array(tasks,np.int64));dqo=cp.asarray(np.array(qoff,np.int64))
  ls=cp.empty(len(tasks)*10,cp.float32);li=cp.empty(len(tasks)*10,cp.int64);out=cp.empty((B,10),cp.int64)
  t=time.perf_counter();qids=np.concatenate([g[1] for g in groups]);qg=cp.empty((len(qids),200),cp.float32);qidx=cp.asarray(qids);cp.take(dq,qidx,axis=0,out=qg)
  gg=[];p=0
  for l,rr,d in groups:
   m=len(rr);a=qg[p:p+m];p+=m;n=int(sizes[l]);scores=cp.empty((m,n),cp.float32);dd=cp.asarray(d)
   gg.append((a,dx[int(offsets[l]):int(offsets[l+1])],scores,dd,did[int(offsets[l]):int(offsets[l+1])]))
  cp.cuda.runtime.deviceSynchronize();metadata_setup_us=(time.perf_counter()-t)*1e6
  def run_scan():scan((len(tasks),),(256,),(dx,did,dq,dtasks,ls,li));merge((B,),(256,),(ls,li,dqo,out))
  def run_gemm():
   set_stream()
   cp.take(dq,qidx,axis=0,out=qg)
   for a,v,s,d,vi in gg:
    gemm(a,v,s);sel((len(a),(len(v)+1023)//1024),(256,),(s,vi,len(v),d,ls,li))
   merge((B,),(256,),(ls,li,dqo,out))
  ref=None
  for name,fn in [('coalesced_fused_scan',run_scan),('list_gemm_fused_select',run_gemm)]:
   fn();cp.cuda.runtime.deviceSynchronize()
   if ref is None:ref=cp.asnumpy(out)
   ans=cp.asnumpy(out);rec=np.array([len(set(a)&set(g))/10 for a,g in zip(ans,gt[lo:lo+B])])
   quality.append(dict(batch=B,lo=lo,variant=name,recall=float(rec.mean()),good_fraction=float(np.mean(rec>=.9)),top10_set_agree_with_scan=float(np.mean([set(a)==set(b) for a,b in zip(ans,ref)]))))
   # Ordinary submission includes all per-list dispatch. Graph tests amortized scheduling separately.
   ordinary=[]
   for rep in range(3):
    t=time.perf_counter_ns();fn();cp.cuda.runtime.deviceSynchronize();ordinary.append((time.perf_counter_ns()-t)/1000)
   stream=cp.cuda.Stream(non_blocking=True)
   with stream:stream.begin_capture();fn();graph=stream.end_capture()
   graph.launch(stream);stream.synchronize();tt=[]
   for rep in range(3):
    a,b=cp.cuda.Event(),cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b)*1000)
   work=int(sum(sizes[l] for l in routes[lo:lo+B].ravel()))*400
   rows.append(dict(batch=B,lo=lo,variant=name,planning_us=planning_us,metadata_setup_us=metadata_setup_us,ordinary_wall_us=float(np.mean(ordinary)),graph_device_us=float(np.mean(tt)),graph_round_us=tt,useful_flops=work,useful_TFLOPs=work/(np.mean(tt)*1e6),groups=len(groups),tiles=len(tasks),materialized_score_bytes=int(sum(z[2].nbytes for z in gg)),gpu_pool_used_bytes=cp.get_default_memory_pool().used_bytes()))
  print('done',B,lo,flush=True)
  del gg,groups,graph,qg,ls,li,dtasks
  Path('list_partial.json').write_text(json.dumps(dict(rows=rows,quality=quality),indent=2))
Path('list_gemm.json').write_text(json.dumps(dict(rows=rows,quality=quality,scope='FP32 full-list scan of same IVF membership/routes, not PQ candidate rerank. TF32 disabled. Offline full index packing/upload excluded; grouping/setup separately charged; ordinary vs amortized graph reported. All native lists used; no candidate pruning.'),indent=2))
print(json.dumps(dict(rows=rows,quality=quality),indent=2))
