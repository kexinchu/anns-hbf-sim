import os,time,json,hashlib,argparse
from pathlib import Path
import numpy as np,cupy as cp,faiss
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['ordinary','profile'],required=True);p.add_argument('--output',required=True);p.add_argument('--scratch-mib',type=int,default=512);a=p.parse_args()
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');O=Path(a.output);O.mkdir(exist_ok=True)
q=np.load(R/'refine_inputs/test_queries.npz')['queries'];reference=np.load(R/'gpu_t2i_test_p256_r1024_b128_candidates.npz')['ids']
faiss.omp_set_num_threads(8);free0,total=cp.cuda.runtime.memGetInfo()
cpu=faiss.read_index(str(R/'refine_inputs/ivf4096_pq40.faiss'));res=faiss.StandardGpuResources();res.setTempMemory(a.scratch_mib*1024**2)
gpu=faiss.index_cpu_to_gpu(res,0,cpu);gpu.nprobe=256
for lo in range(0,len(q),128):gpu.search(np.ascontiguousarray(q[lo:lo+128]),1024)
cp.cuda.runtime.deviceSynchronize();free1,_=cp.cuda.runtime.memGetInfo()
rows=[]
if a.mode=='ordinary':
 for rep in range(5):
  for lo in range(0,len(q),128):
   qq=np.ascontiguousarray(q[lo:lo+128]);st=time.perf_counter_ns();d,i=gpu.search(qq,1024);en=time.perf_counter_ns()
   assert np.array_equal(np.sort(i,axis=1),np.sort(reference[lo:lo+128],axis=1))
   rows.append(dict(repeat=rep,lo=lo,us=(en-st)/1000))
else:
 qq=np.ascontiguousarray(q[:128]);cp.cuda.runtime.profilerStart();cp.cuda.nvtx.RangePush('ivfpq_B128_R1024_p256')
 d,i=gpu.search(qq,1024);cp.cuda.runtime.deviceSynchronize();cp.cuda.nvtx.RangePop();cp.cuda.runtime.profilerStop()
 assert np.array_equal(np.sort(i,axis=1),np.sort(reference[:128],axis=1))
result=dict(mode=a.mode,rows=rows,mean_us=float(np.mean([v['us'] for v in rows])) if rows else None,
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),query_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
 candidate_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),live_increment_bytes=free0-free1,scratch_bytes=a.scratch_mib*1024**2,
 faiss=faiss.__version__,cupy=cp.__version__,resource_allocations=res.getMemoryInfo(),parameters=dict(batch=128,nprobe=256,R=1024,index='IVF4096PQ40',metric='IP'))
(O/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
