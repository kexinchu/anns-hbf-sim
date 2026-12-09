"""GPU index and scratch allocation ledger, remote cloudsys02 GPU0."""
from pathlib import Path
import gc,json
import cupy as cp
import faiss
import numpy as np
R=Path(__file__).resolve().parent
rows=[]
for codec in (12,24):
 cp.cuda.Device(0).synchronize();before,total=cp.cuda.runtime.memGetInfo()
 cpu=faiss.read_index(str(R/('ivf4096_pq'+str(codec)+'.faiss')))
 res=faiss.StandardGpuResources();res.setTempMemory(512*1024**2)
 opts=faiss.GpuClonerOptions()
 gpu=faiss.index_cpu_to_gpu(res,0,cpu,opts);gpu.nprobe=64
 q=np.load(R/'validation_queries.npz')['queries'][:128]
 gpu.search(q,512 if codec==12 else 64)
 cp.cuda.Device(0).synchronize();after,_=cp.cuda.runtime.memGetInfo()
 rows.append(dict(codec=codec,device_total_bytes=int(total),initial_free_bytes=int(before),loaded_free_bytes=int(after),incremental_live_bytes=int(before-after),ntotal=cpu.ntotal,nlist=cpu.nlist,pq_code_bytes=cpu.ntotal*codec,id_bytes=cpu.ntotal*8,configured_scratch_bytes=512*1024**2,faiss_resource_allocations=res.getMemoryInfo(),scope='live after largest measured batch; not whole-process high-watermark; excludes raw vectors'))
 del gpu,res,cpu;gc.collect()
(R/'gpu_memory.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
