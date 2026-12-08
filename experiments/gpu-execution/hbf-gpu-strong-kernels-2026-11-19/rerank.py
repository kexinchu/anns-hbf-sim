import cupy as cp,numpy as np,json,time,os,hashlib
from pathlib import Path
from kernels import module,SRC
P=Path('/home/kec23008/hbf-real-rerank-2026-11-19');R=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
q=np.load(R/'refine_inputs/test_queries.npz')['queries'];gt=np.load(R/'refine_inputs/test_gt.npz')['ids'];ids=np.load(R/'gpu_t2i_test_p256_r1024_b128_candidates.npz')['ids']
mod=module();select=mod.get_function('select10');rows=[];qual=[]
for B in (1,32,128):
 for fmt in ('fp32','bf16'):
  payload=np.load(P/(fmt+'.npy'),mmap_mode='r');dtype=payload.dtype
  pin=cp.cuda.alloc_pinned_memory(B*1024*200*dtype.itemsize);host=np.frombuffer(pin,dtype=dtype,count=B*1024*200).reshape(B,1024,200)
  dx=cp.empty(host.shape,dtype);dq=cp.empty((B,200),cp.float32);ds=cp.empty((B,1024),cp.float32);out=cp.empty((B,10),cp.int32);soa=cp.empty((B,200,1024),dtype)
  variants=['scalar_cupy','scalar_cub','warp_cub','soa_cub','fused']
  def call(v):
   if v=='fused':mod.get_function('fused_'+fmt)((B,),(256,),(dx,dq,out));return out
   if v=='warp_cub':mod.get_function('warp_'+fmt)((128,B),(256,),(dx,dq,ds))
   else:mod.get_function('scalar_'+fmt+('_soa' if v=='soa_cub' else '_aos'))((4,B),(256,),((soa if v=='soa_cub' else dx),dq,ds))
   if v=='scalar_cupy':
    p=cp.argpartition(ds,9,axis=1)[:,:10];return cp.take_along_axis(p,cp.argsort(cp.take_along_axis(ds,p,axis=1),axis=1),axis=1)
   select((B,),(256,),(ds,out));return out
  # Compile and warm all paths.
  dx.set(payload[:B]);dq.set(q[:B]);cp.copyto(soa,dx.transpose(0,2,1))
  for v in variants:call(v)
  cp.cuda.runtime.deviceSynchronize()
  if os.getenv('PROFILE'):
   if B==128 and fmt=='bf16':
    for v in variants:call(v)
    cp.cuda.runtime.deviceSynchronize();raise SystemExit(0)
   continue
  # Device-resident CUDA graph, first real batch; no host staging.
  for v in variants:
   if v=='scalar_cupy':
    tt=[]
    for _ in range(5):
     start=time.perf_counter_ns()
     for _ in range(10):call(v)
     cp.cuda.runtime.deviceSynchronize();tt.append((time.perf_counter_ns()-start)/10000)
    rows.append(dict(batch=B,format=fmt,variant=v,scope='resident_dot_top10_host_wall',us=float(np.mean(tt)),round_us=tt))
    continue
   stream=cp.cuda.Stream(non_blocking=True)
   with stream:
    stream.begin_capture()
    for _ in range(10):call(v)
    graph=stream.end_capture()
   graph.launch(stream);stream.synchronize();tt=[]
   for _ in range(5):
    a,b=cp.cuda.Event(),cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b)*100)
   rows.append(dict(batch=B,format=fmt,variant=v,scope='resident_dot_top10_graph',us=float(np.mean(tt)),round_us=tt))
  # Continuous staged host payload -> returned IDs, all 1024 queries, 3 repeats.
  for rep in range(3):
   for v in variants[rep:]+variants[:rep]:
    outputs=[];tt=[]
    for lo in range(0,1024,B):
     start=time.perf_counter_ns();np.copyto(host,payload[lo:lo+B]);dx.set(host);dq.set(q[lo:lo+B])
     if v=='soa_cub':cp.copyto(soa,dx.transpose(0,2,1))
     pos=cp.asnumpy(call(v));answer=np.take_along_axis(ids[lo:lo+B],pos,axis=1);tt.append((time.perf_counter_ns()-start)/1000);outputs.append(answer)
    rows.append(dict(batch=B,format=fmt,variant=v,scope='host_payload_to_ids',repeat=rep,us=float(np.mean(tt)),p99_us=float(np.quantile(tt,.99))))
    if rep==2:
     ans=np.concatenate(outputs);rec=np.array([len(set(a)&set(g))/10 for a,g in zip(ans,gt)])
     qual.append(dict(batch=B,format=fmt,variant=v,recall=float(rec.mean()),good_fraction=float(np.mean(rec>=.9))))
  print('done',B,fmt,flush=True)
Path('rerank.json').write_text(json.dumps(dict(rows=rows,quality=qual,kernel_sha=hashlib.sha256(SRC.encode()).hexdigest(),scope='All variants same frozen candidate IDs, FP32 query, common allowed resources. SoA resident excludes layout conversion; host-payload timings include conversion. No producer/storage.'),indent=2))
print(json.dumps(dict(rows=rows,quality=qual),indent=2))
