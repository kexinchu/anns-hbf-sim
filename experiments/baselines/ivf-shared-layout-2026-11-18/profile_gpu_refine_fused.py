from pathlib import Path
import numpy as np,cupy as cp,time,json
R=Path(__file__).resolve().parent;D=R/'refine_inputs';q=np.load(D/'queries.npy');rows=[]
kernel=cp.RawKernel(r'''
extern "C" __global__ void refine(const float* x,const float* q,int* out,int K,int D){
 int r=blockIdx.x,t=threadIdx.x;__shared__ float dist[256], val[256];__shared__ int ix[256];
 float v=3.402823466e38F;if(t<K){v=0;for(int j=0;j<D;j++){float a=x[(r*K+t)*D+j]-q[r*D+j];v+=a*a;}}dist[t]=v;__syncthreads();
 for(int k=0;k<10;k++){val[t]=dist[t];ix[t]=t;__syncthreads();for(int s=128;s;s/=2){if(t<s && (val[t+s]<val[t] || (val[t+s]==val[t] && ix[t+s]<ix[t]))){val[t]=val[t+s];ix[t]=ix[t+s];}__syncthreads();}if(t==0){out[r*10+k]=ix[0];dist[ix[0]]=3.402823466e38F;}__syncthreads();}
}''','refine',options=('--fmad=false',))

for f in sorted(D.glob('*_vectors.npy')):
 name=f.stem[:-8];batch=int(name.split('_b')[-1]);x=np.load(f);ids=np.load(D/(name+'_ids.npy'));N,K,d=x.shape
 # Reusable pinned staging: copying fetched vectors into this buffer is outside GPU transfer timing.
 pin=cp.cuda.alloc_pinned_memory(batch*K*d*4);host=np.frombuffer(pin,dtype=np.float32,count=batch*K*d).reshape(batch,K,d)
 dev=cp.empty((batch,K,d),dtype=cp.float32);dq=cp.empty((batch,d),dtype=cp.float32)
 phases=[];outputs=[]
 for rep in range(4):
  out=[]
  for lo in range(0,N,batch):
   end=min(N,lo+batch);size=end-lo
   np.copyto(host[:size],x[lo:end]);dq[:size].set(q[lo:end]);cp.cuda.Device().synchronize()
   t=time.perf_counter_ns();dev[:size].set(host[:size]);cp.cuda.Device().synchronize();t1=time.perf_counter_ns()
   top=cp.empty((size,10),dtype=cp.int32);kernel((size,),(256,),(dev[:size],dq[:size],top,K,d));cp.cuda.Device().synchronize();t2=time.perf_counter_ns()
   topcpu=cp.asnumpy(top);t3=time.perf_counter_ns();out.append(np.take_along_axis(ids[lo:end],topcpu,axis=1))
   if rep:phases.append([(t1-t)/1000,(t2-t1)/1000,(t3-t2)/1000,(t3-t)/1000])
  if rep==3:outputs=np.concatenate(out)
 a=np.asarray(phases);row=dict(name=name,batch=batch,width=K,queries=N,repeats=3,h2d_mean_us=float(a[:,0].mean()),compute_mean_us=float(a[:,1].mean()),d2h_mean_us=float(a[:,2].mean()),total_mean_us=float(a[:,3].mean()),total_p99_us=float(np.percentile(a[:,3],99)))
 rows.append(row);np.save(D/(name+'_fused_gpu_results.npy'),outputs);print(row,flush=True)
 del dev,dq,x;cp.get_default_memory_pool().free_all_blocks()
(R/'gpu_refine_fused_profile.json').write_text(json.dumps(dict(scope='Native fused CUDA FP32 raw exact L2/top10 from pre-gathered pinned host vectors; excludes host gather/staging, query copy and HBF; sequential phase synchronization; output returns host positions then IDs mapped on CPU',rows=rows),indent=2))
