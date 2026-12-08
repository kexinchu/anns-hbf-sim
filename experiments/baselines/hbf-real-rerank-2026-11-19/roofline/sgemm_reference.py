import cupy as cp,json,os
from pathlib import Path
assert os.environ.get('NVIDIA_TF32_OVERRIDE')=='0'
rows=[]
for m,n,k in [(8192,8192,8192),(128,1024,200),(1024,2441,200)]:
 a=cp.ones((m,k),cp.float32);b=cp.ones((k,n),cp.float32);c=cp.empty((m,n),cp.float32)
 for _ in range(5):cp.matmul(a,b,out=c)
 cp.cuda.runtime.deviceSynchronize();times=[]
 for _ in range(5):
  st,en=cp.cuda.Event(),cp.cuda.Event();st.record()
  for _ in range(5):cp.matmul(a,b,out=c)
  en.record();en.synchronize();times.append(cp.cuda.get_elapsed_time(st,en)/5)
 ms=sum(times)/len(times)
 rows.append(dict(m=m,n=n,k=k,ms=ms,TFLOPs=2*m*n*k/(ms*1e9),round_ms=times))
 assert bool(cp.all(c==k).item())
Path('sgemm_reference.json').write_text(json.dumps({'scope':'Synthetic dense all-pairs cuBLAS FP32 reference, TF32 disabled; not ANNS throughput, all-one operands; warm resident input/output; no locked clock','rows':rows},indent=2))
print(rows)
