"""Identical trained IVF-PQ codebook on GPU, validation-only phase measurements."""
from pathlib import Path
import json,time,subprocess
import numpy as np
import faiss
R=Path(__file__).resolve().parent
selection=json.loads((R/'selection_pq24.json').read_text())
trace=np.load(R/'validation_pq24_trace.npz');queries=np.ascontiguousarray(trace['queries'])
faiss.omp_set_num_threads(8)
cpu=faiss.read_index(str(R/'ivf4096_pq24.faiss'))
res=faiss.StandardGpuResources();res.setTempMemory(512*1024**2)
opt=faiss.GpuClonerOptions();opt.useFloat16=False
index=faiss.index_cpu_to_gpu(res,0,cpu,opt)
index.nprobe=selection['nprobe'];width=selection['rerank']
rows=[]
for batch in (1,32,128):
 for repeat in range(4):
  times=[];outputs=[];scores=[]
  for lo in range(0,len(queries),batch):
   q=np.ascontiguousarray(queries[lo:lo+batch]);start=time.perf_counter_ns()
   d,ids=index.search(q,width)
   elapsed=(time.perf_counter_ns()-start)/1000
   times.append(elapsed);outputs.append(ids);scores.append(d)
  if repeat:rows.append(dict(batch=batch,repeat=repeat,queries=len(queries),mean_batch_us=float(np.mean(times)),p99_batch_us=float(np.percentile(times,99)),total_s=sum(times)/1e6))
  if repeat==3:
   out=np.concatenate(outputs);dd=np.concatenate(scores)
   overlap=np.asarray([len(set(a)&set(b))/width for a,b in zip(out,trace['ids'])])
   np.savez_compressed(R/('gpu_pq24_validation_b'+str(batch)+'_candidates.npz'),ids=out,scores=dd)
   rows[-1]['candidate_overlap_mean']=float(overlap.mean());rows[-1]['candidate_overlap_min']=float(overlap.min())
print(json.dumps(rows,indent=2),flush=True)
(R/'gpu_pq24_profile.json').write_text(json.dumps(dict(rows=rows,gpu='cloudsys02 RTX A6000 GPU0',faiss=faiss.__version__,nprobe=index.nprobe,rerank=width,host_roundtrip_included=True,scratch_bytes=512*1024**2),indent=2)+'\n')
