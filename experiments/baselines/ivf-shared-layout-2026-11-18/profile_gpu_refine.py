from pathlib import Path
import numpy as np,cupy as cp,time,json
R=Path(__file__).resolve().parent;D=R/'refine_inputs';q=np.load(D/'queries.npy');rows=[]
for f in sorted(D.glob('*_vectors.npy')):
 name=f.stem[:-8];batch=int(name.split('_b')[-1]);x=np.load(f);ids=np.load(D/(name+'_ids.npy'));N,K,d=x.shape
 # Reusable pinned staging: copying fetched vectors into this buffer is outside GPU transfer timing.
 pin=cp.cuda.alloc_pinned_memory(batch*K*d*4);host=np.frombuffer(pin,dtype=np.float32).reshape(batch,K,d)
 dev=cp.empty((batch,K,d),dtype=cp.float32);dq=cp.empty((batch,d),dtype=cp.float32)
 phases=[];outputs=[]
 for rep in range(4):
  out=[]
  for lo in range(0,N,batch):
   end=min(N,lo+batch);size=end-lo
   np.copyto(host[:size],x[lo:end]);dq[:size].set(q[lo:end]);cp.cuda.Device().synchronize()
   t=time.perf_counter_ns();dev[:size].set(host[:size]);cp.cuda.Device().synchronize();t1=time.perf_counter_ns()
   ds=cp.sum((dev[:size]-dq[:size,None,:])**2,axis=2);part=cp.argpartition(ds,9,axis=1)[:,:10];val=cp.take_along_axis(ds,part,axis=1);order=cp.argsort(val,axis=1);top=cp.take_along_axis(part,order,axis=1);cp.cuda.Device().synchronize();t2=time.perf_counter_ns()
   topcpu=cp.asnumpy(top);t3=time.perf_counter_ns();out.append(np.take_along_axis(ids[lo:end],topcpu,axis=1))
   if rep:phases.append([(t1-t)/1000,(t2-t1)/1000,(t3-t2)/1000,(t3-t)/1000])
  if rep==3:outputs=np.concatenate(out)
 a=np.asarray(phases);row=dict(name=name,batch=batch,width=K,queries=N,repeats=3,h2d_mean_us=float(a[:,0].mean()),compute_mean_us=float(a[:,1].mean()),d2h_mean_us=float(a[:,2].mean()),total_mean_us=float(a[:,3].mean()),total_p99_us=float(np.percentile(a[:,3],99)))
 rows.append(row);np.save(D/(name+'_gpu_results.npy'),outputs);print(row,flush=True)
 del dev,dq,x;cp.get_default_memory_pool().free_all_blocks()
(R/'gpu_refine_profile.json').write_text(json.dumps(dict(scope='Native CuPy FP32 raw exact L2/top10 from pre-gathered pinned host vectors; excludes host gather/staging, query copy and HBF; sequential phase synchronization; output returns host positions then IDs mapped on CPU',rows=rows),indent=2))
