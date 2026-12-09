import cupy as cp,numpy as np,json,time
from pathlib import Path
from kernels import module
from cuvs.common import Resources
from cuvs.neighbors import refine
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=Path('/home/kec23008/hbf-real-rerank-2026-11-19');mod=module();rows=[];quality=[]
q=np.load(R/'refine_inputs/test_queries.npz')['queries'];ids=np.load(R/'gpu_t2i_test_p256_r1024_b128_candidates.npz')['ids'];gt=np.load(R/'refine_inputs/test_gt.npz')['ids'];resources=Resources(stream=cp.cuda.get_current_stream().ptr)
for B in (1,32,128):
 for fmt in ('fp32','bf16'):
  host=np.load(P/(fmt+'.npy'),mmap_mode='r');dx=cp.asarray(host[:B]);dq=cp.asarray(q[:B]);out=cp.empty((B,10),cp.int32);part=cp.empty((B,160),cp.float32);pos=cp.empty((B,160),cp.int32)
  candidates=cp.arange(B*1024,dtype=cp.int64).reshape(B,1024);nativeids=cp.empty((B,10),cp.int64);natived=cp.empty((B,10),cp.float32)
  variants=['tile64','tile128','tile256']+(['cuvs_refine'] if fmt=='fp32' else [])
  def call(v):
   if v=='cuvs_refine':refine(dx.reshape(-1,200),dq,candidates,k=10,metric='inner_product',indices=nativeids,distances=natived,resources=resources);return nativeids
   tile=int(v[4:]);mod.get_function('tiled_'+fmt+'_'+str(tile))((1024//tile,B),(128,),(dx,dq,part,pos));mod.get_function('merge_parts')((B,),(128,),(part,pos,out,1024//tile*10));return out
  for v in variants:
   dx.set(host[:B]);dq.set(q[:B])
   call(v);cp.cuda.runtime.deviceSynchronize();tt=[]
   for rep in range(5):
    a,b=cp.cuda.Event(),cp.cuda.Event();a.record()
    for _ in range(20):call(v)
    b.record();b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b)*50)
   rows.append(dict(batch=B,format=fmt,variant=v,scope='resident_events_including_submission_gaps',us=float(np.mean(tt))))
   if v!='cuvs_refine':
    stream=cp.cuda.Stream(non_blocking=True)
    with stream:
     stream.begin_capture()
     for _ in range(20):call(v)
     graph=stream.end_capture()
    graph.launch(stream);stream.synchronize();tt=[]
    for _ in range(5):
     a,b=cp.cuda.Event(),cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b)*50)
    rows.append(dict(batch=B,format=fmt,variant=v,scope='resident_graph',us=float(np.mean(tt))))
   ans=[]
   for lo in range(0,1024,B):
    dx.set(host[lo:lo+B]);dq.set(q[lo:lo+B]);p=cp.asnumpy(call(v));p=p%1024 if v=='cuvs_refine' else p;ans.append(np.take_along_axis(ids[lo:lo+B],p,axis=1))
   rec=np.array([len(set(a)&set(g))/10 for a,g in zip(np.concatenate(ans),gt)]);quality.append(dict(batch=B,format=fmt,variant=v,recall=float(rec.mean()),good_fraction=float(np.mean(rec>=.9))))
  print('done',B,fmt,flush=True)
Path('tiled_native.json').write_text(json.dumps(dict(rows=rows,quality=quality,scope='Native cuVS26.02 FP32 only; BF16 unsupported by native API. Same pre-gathered candidate values; native candidate positions are global flattened addresses. Native timings include host API dispatch gaps; not graphed.'),indent=2));print(json.dumps(dict(rows=rows,quality=quality),indent=2))
