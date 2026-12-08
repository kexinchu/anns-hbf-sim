"""A6000 B1 full-score plus frontier-256 merge microbenchmark."""
import os,time,json,subprocess,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
UUID='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'
def foreign():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 return [r for r in s.splitlines() if r.split(',')[0].strip()==UUID and int(r.split(',')[1])!=os.getpid()]
deadline=time.monotonic()+1200
while foreign():
 if time.monotonic()>deadline:raise RuntimeError('GPU occupied; no measurement performed')
 time.sleep(.5)
os.environ['CUDA_VISIBLE_DEVICES']=UUID
import cupy as cp
def guard():
 f=foreign()
 with (P/'gpu_guard.jsonl').open('a') as o:o.write(json.dumps(dict(time=time.time(),foreign=f))+'\n')
 if f:raise RuntimeError('GPU contention, results invalid')
guard()
source=r'''
extern "C" __global__ void score(const unsigned char* p,const float* q,float* out,int n){
 int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
 if(v>=n)return;
 const float*x=(const float*)(p+(v/3)*4096+(v%3)*1056);
 float s=0;for(int i=l;i<200;i+=32)s+=x[i]*q[i];
 for(int o=16;o;o/=2)s+=__shfl_down_sync(0xffffffff,s,o);
 if(!l)out[v]=s;
}
'''
score=cp.RawKernel(source,'score',options=('--fmad=false',))
base=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,200))
q=np.load('/home/kec23008/trace-page-layout-10m-2026-12-03/validation.npy')[1]
dq=cp.asarray(q);rng=np.random.default_rng(20261203);rows=[]
for pages in [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]:
 guard();n=pages*3
 ids=rng.choice(10_000_000,n+256,replace=False).astype('i4');x=np.asarray(base[ids[:n]])
 host=np.zeros((pages,4096),'u1')
 for j in range(3):host[:,j*1056:j*1056+800]=x[j::3].copy().view('u1').reshape(pages,800)
 data=cp.asarray(host);out=cp.empty(n,'f4')
 prior=cp.asarray(np.einsum('ij,j->i',np.asarray(base[ids[n:]]),q,optimize=False))
 did=cp.asarray(ids);last=None
 def work():
  global last
  score(((n*32+127)//128,),(128,),(data,dq,out,np.int32(n)))
  scores=cp.concatenate((out,prior));ix=cp.lexsort(cp.stack((did,-scores)))[:256]
  last=(did[ix],scores[ix])
 for _ in range(5):work()
 cp.cuda.Stream.null.synchronize()
 actual=out.get();ref=x.astype('f8')@q.astype('f8')
 assert np.allclose(actual,ref,rtol=2e-5,atol=3e-6)
 refs=np.concatenate((actual,prior.get()));expect=ids[np.lexsort((ids,-refs))[:256]]
 assert np.array_equal(last[0].get(),expect)
 samples=[]
 # Honest event envelope includes host launch gaps; no implied pure kernel time.
 for _ in range(15):
  st,en=cp.cuda.Event(),cp.cuda.Event();st.record();work();en.record();en.synchronize()
  samples.append(cp.cuda.get_elapsed_time(st,en)*1000)
 # D2H frontier bridge for the CPU-controlled endpoint, measured separately.
 bridge=[]
 for _ in range(15):
  t=time.perf_counter_ns();last[0].get();last[1].get();bridge.append((time.perf_counter_ns()-t)/1000)
 warm=None
 try:
  stream=cp.cuda.Stream(non_blocking=True)
  with stream:
   stream.begin_capture()
   for _ in range(10):work()
   cap=stream.end_capture()
  tmp=[]
  for _ in range(7):
   st,en=cp.cuda.Event(),cp.cuda.Event();st.record(stream);cap.launch(stream);en.record(stream);en.synchronize();tmp.append(cp.cuda.get_elapsed_time(st,en)*1000/10)
  warm=tmp
 except Exception as e:
  (P/'capture_error.txt').write_text(repr(e))
 row=dict(pages=pages,vectors=n,L=256,event_us=float(np.median(samples)),event_samples=samples,
          graph_us=float(np.median(warm)) if warm else None,graph_samples=warm,
          bridge_us=float(np.median(bridge)),bridge_samples=bridge,score_error=float(np.max(np.abs(actual-ref))),top256_correct=True)
 rows.append(row);(P/'full_compute.json').write_text(json.dumps(rows,indent=2));print(row['pages'],row['event_us'],row['graph_us'],flush=True)
guard()
(P/'bench_done.json').write_text(json.dumps(dict(complete=True,gpu=UUID,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cupy=cp.__version__,note='real score+full lexsort frontier merge; actual host launch envelope and CUDA Graph separately; no HBF measured'),indent=2))
