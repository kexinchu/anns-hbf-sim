"""Native GPU index measurements using explicit frozen configuration arguments."""
import argparse,json,time
from pathlib import Path
import numpy as np
import cupy as cp
import faiss
p=argparse.ArgumentParser()
p.add_argument('--index',required=True);p.add_argument('--queries',required=True)
p.add_argument('--nprobe',type=int,required=True);p.add_argument('--width',type=int,required=True)
p.add_argument('--prefix',required=True)
a=p.parse_args();q=np.load(a.queries)['queries'];faiss.omp_set_num_threads(8)
cp.cuda.Device(0).synchronize();initial,total=cp.cuda.runtime.memGetInfo()
cpu=faiss.read_index(a.index);res=faiss.StandardGpuResources();res.setTempMemory(512*1024**2)
gpu=faiss.index_cpu_to_gpu(res,0,cpu);gpu.nprobe=a.nprobe
rows=[]
for batch in (1,32,128):
 for repeat in range(4):
  times=[];outputs=[];scores=[]
  for lo in range(0,len(q),batch):
   qq=np.ascontiguousarray(q[lo:lo+batch]);start=time.perf_counter_ns();d,ids=gpu.search(qq,a.width)
   times.append((time.perf_counter_ns()-start)/1000);outputs.append(ids);scores.append(d)
  if repeat:rows.append(dict(batch=batch,repeat=repeat,mean_batch_us=float(np.mean(times)),p99_batch_us=float(np.percentile(times,99)),queries=len(q)))
  if repeat==3:np.savez_compressed(a.prefix+'_b'+str(batch)+'_candidates.npz',ids=np.concatenate(outputs),scores=np.concatenate(scores))
cp.cuda.Device(0).synchronize();after,_=cp.cuda.runtime.memGetInfo()
obj=dict(index=a.index,nprobe=a.nprobe,rerank=a.width,metric=cpu.metric_type,faiss=faiss.__version__,rows=rows,gpu_total_bytes=int(total),incremental_live_bytes=int(initial-after),scratch_bytes=512*1024**2,resource_allocations=res.getMemoryInfo(),scope='native candidate generation including host query/ID roundtrip; live memory snapshot, no raw vector or HBF execution')
Path(a.prefix+'_profile.json').write_text(json.dumps(obj,indent=2)+'\n');print(json.dumps(obj,indent=2))
