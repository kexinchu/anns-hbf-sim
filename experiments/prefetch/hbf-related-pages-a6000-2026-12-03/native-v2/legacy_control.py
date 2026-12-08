"""Identical 16-page values for legacy lexsort attribution; never used for final searches."""
import numpy as np,cupy as cp,json
from pathlib import Path
p=Path(__file__).resolve().parent;n=48
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',mode='r',dtype='f4',shape=(25000000,200))[:n+256].copy();q=np.fromfile(p/'queries.f32',dtype='f4').reshape(176,200)[80]
prior=np.zeros(256,'f4')
for d in range(200):prior=np.float32(prior+np.float32(x[n:,d]*q[d]))
dx=cp.asarray(x[:n]);dq=cp.asarray(q);dp=cp.asarray(prior);ids=cp.asarray(np.r_[np.arange(n,n+256),np.arange(n)].astype('i4'));out=cp.empty(n,'f4')
k=cp.RawKernel('''extern "C" __global__ void dist(const float*x,const float*q,float*out,int n){int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(v>=n)return;float s=0;for(int d=l;d<200;d+=32)s+=x[v*200+d]*q[d];for(int o=16;o;o/=2)s+=__shfl_down_sync(0xffffffff,s,o);if(!l)out[v]=s;}''','dist',options=('--fmad=false',))
def distance():k(((n*32+127)//128,),(128,),(dx,dq,out,np.int32(n)))
def merge():
 global result
 s=cp.concatenate((dp,out));ix=cp.lexsort(cp.stack((ids,-s)))[:256];result=ids[ix],s[ix]
distance();merge();cp.cuda.Stream.null.synchronize();reference=ids.get()[np.lexsort((ids.get(),-np.r_[prior,out.get()]))[:256]];assert np.array_equal(result[0].get(),reference)
rows=[]
for name,fn in [('distance',distance),('legacy_frontier',merge),('legacy_combined',lambda:(distance(),merge()))]:
 st=cp.cuda.Stream(non_blocking=True)
 with st:
  for _ in range(5):fn()
 st.synchronize()
 with st:
  st.begin_capture()
  for _ in range(100):fn()
  graph=st.end_capture()
 samples=[]
 for _ in range(9):
  a,b=cp.cuda.Event(),cp.cuda.Event();a.record(st);graph.launch(st);b.record(st);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)*10)
 rows.append(dict(stage=name,graph_us=float(np.median(samples)),samples=samples))
(p/'legacy_control.json').write_text(json.dumps(dict(pages=16,beam=256,data='same prefix rows and test query80 as native micro',correct=True,measurements=rows),indent=2));print(rows)
