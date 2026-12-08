"""Measured A6000 stage envelopes, not calibrated HBM/GPU timing prediction."""
import os,json,time,subprocess
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent

def guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 foreign=[r for r in rows if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=os.getpid()]
 with (P/'gpu_guard.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),pid=os.getpid(),foreign=foreign))+'\n')
 if foreign:raise RuntimeError('GPU1 busy; no benchmark started/continued: '+str(foreign))

def main():
 guard();import cupy as cp
 source=r'''
 extern "C" __global__ void score(const float* records,const float* query,float* out,int n){
  int w=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(w>=n)return;float v=0;
  for(int d=lane;d<200;d+=32)v+=records[w*264+d]*query[w*200+d];
  for(int delta=16;delta;delta/=2)v+=__shfl_down_sync(0xffffffff,v,delta);
  if(!lane)out[w]=v;
 }
 extern "C" __global__ void merge(const float* in,float* out,int n,int pow){
  extern __shared__ float a[];unsigned int* ids=(unsigned int*)(a+pow);
  for(int i=threadIdx.x;i<pow;i+=blockDim.x){a[i]=i<n?in[i]:-1.0e30f;ids[i]=i;}
  __syncthreads();
  for(int k=2;k<=pow;k*=2)for(int j=k/2;j;j/=2){
   for(int i=threadIdx.x;i<pow;i+=blockDim.x){int m=i^j;if(m>i){bool greater=a[i]>a[m]||(a[i]==a[m]&&ids[i]<ids[m]);bool want=(i&k)==0;if(greater!=want){float v=a[i];a[i]=a[m];a[m]=v;unsigned u=ids[i];ids[i]=ids[m];ids[m]=u;}}}__syncthreads();
  }
  for(int i=threadIdx.x;i<n;i+=blockDim.x)out[i]=a[i];
 }
 extern "C" __global__ void control(const unsigned* adj,const unsigned char* visited,unsigned* marker,unsigned* out,int n,unsigned epoch){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){unsigned v=adj[i];out[i]=!visited[v]&&atomicExch(marker+v,epoch)!=epoch?v:0xffffffffu;}
 }
 '''
 mod=cp.RawModule(code=source,options=('--std=c++17','--fmad=false'))
 ks,km,kc=[mod.get_function(n) for n in ['score','merge','control']]
 rng=np.random.default_rng(81007)
 # Real FP32 vectors from the same corpus, padded with adjacency record space.
 base=np.memmap('/dev/shm/hbf_gemm25m_base.f32','f4',mode='r',shape=(25000000,200))
 rows=rng.choice(10000000,96,replace=False);records=np.zeros((96,264),'f4');records[:,:200]=base[rows]
 query=np.load(P.parent/'followup/queries.npy')[:96].copy()
 rec=cp.asarray(records);qu=cp.asarray(query);out=cp.zeros(8192,'f4');sin=cp.asarray(rng.normal(size=8192).astype('f4'))
 adj=cp.asarray(rng.integers(0,10000000,8192,dtype='u4'));visited=cp.zeros(10000000,'u1');marker=cp.zeros(10000000,'u4');idsout=cp.zeros(8192,'u4');stream=cp.cuda.Stream(non_blocking=True)
 def measure(fn,reps=100):
  guard()
  with stream:
   fn(999999);stream.synchronize();stream.begin_capture()
   for r in range(reps):fn(r+1)
   graph=stream.end_capture()
   graph.launch(stream);stream.synchronize();times=[]
   for _ in range(7):
    start=cp.cuda.Event();end=cp.cuda.Event();start.record(stream);graph.launch(stream);end.record(stream);end.synchronize();times.append(cp.cuda.get_elapsed_time(start,end)*1e6/reps)
  return dict(median_ns=float(np.median(times)),min_ns=float(min(times)),max_ns=float(max(times)),samples_ns=times)
 results=[]
 for n in [1,2,3,6,12,24,48,96]:
  fn=lambda r,n=n:ks(((n+3)//4,),(128,),(rec,qu,out,np.int32(n)))
  timing=measure(fn);got=cp.asnumpy(out[:n]);expected=(records[:n,:200].astype('f8')*query[:n].astype('f8')).sum(1);assert np.allclose(got,expected,rtol=2e-5,atol=2e-5)
  results.append(dict(kind='S',n=n,**timing))
 for n in [1,16,32,64,96,128,192,256,384,512,768,1024,1536,2048,3072,4096,8192]:
  power=1<<(n-1).bit_length();fn=lambda r,n=n,power=power:km((1,),(256,),(sin,out,np.int32(n),np.int32(power)),shared_mem=power*8)
  # 8192 requires64KiB dynamic shared; use bound4096 for this workload.
  if n>4096:continue
  timing=measure(fn);assert np.array_equal(cp.asnumpy(out[:n]),np.sort(cp.asnumpy(sin[:n]))[::-1]);results.append(dict(kind='M',n=n,**timing))
 for n in [1,32,64,128,256,512,1024,2048,4096]:
  fn=lambda r,n=n:kc(((n+127)//128,),(128,),(adj,visited,marker,idsout,np.int32(n),np.uint32(r)))
  timing=measure(fn);marker.fill(0);fn(12345);stream.synchronize();got=cp.asnumpy(idsout[:n]);assert set(map(int,got[got!=2**32-1]))==set(map(int,cp.asnumpy(adj[:n])))
  results.append(dict(kind='C',n=n,**timing))
 (P/'gpu_costs.json').write_text(json.dumps(dict(rows=results,method='captured100-kernel graph;7 event samples; warmed inputs; same-corpus200D FP32 scoring; bitonic merge; adjacency+visited+atomic dedup; CUDA envelopes include GDDR6 access; separate stage prototypes, not full search calibration',source_rows=rows.tolist(),numeric_checks_passed=True,hardware_accepted=False),indent=2))
 (P/'costs.txt').write_text(''.join(f"{r['kind']} {r['n']} {int(np.ceil(r['median_ns']*1000))}\n" for r in results))
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
