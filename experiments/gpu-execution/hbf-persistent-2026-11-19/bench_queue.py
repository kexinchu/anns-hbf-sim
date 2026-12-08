import ctypes as C,json,time
from pathlib import Path
import numpy as np
P=Path('/home/kec23008/ivf-shared-layout-2026-11-18');q=np.ascontiguousarray(np.load(P/'refine_inputs/test_queries.npz')['queries'],dtype=np.float32);gt=np.load(P/'refine_inputs/test_gt.npz')['ids'];ids=np.ascontiguousarray(np.load(P/'gpu_t2i_test_p256_r1024_b128_candidates.npz')['ids'],dtype=np.int64);x=np.ascontiguousarray(np.load('/home/kec23008/hbf-real-rerank-2026-11-19/bf16.npy'),dtype=np.uint16)
assert q.shape==(1024,200) and x.shape==(1024,1024,200)
l=C.CDLL('./libqueue.so');l.create.argtypes=[C.c_void_p,C.c_void_p,C.c_int];l.create.restype=C.c_void_p;l.setup.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.POINTER(C.c_double)];l.execute.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p];l.stop.argtypes=[C.c_void_p,C.c_int]
c=l.create(x.ctypes.data,ids.ctypes.data,len(q));assert c;del x
rows=[];ref=None
modes=[('ordinary',0,0),('graph',1,0),('persistent21',2,21),('persistent83',2,83),('persistent167',2,167)]
for B in [1,32,128]:
 starts=np.arange(0,1024,B,dtype=np.int32);times=np.empty(len(starts),np.float64);ans=np.empty((len(starts),B,10),np.int64)
 for rep in range(5):
  for name,mode,workers in modes[rep:]+modes[:rep]:
   init=C.c_double();status=l.setup(c,mode,B,workers,C.byref(init))
   if status==-3:print('unsupported occupancy',name,flush=True);continue
   assert status==0,status
   warm=np.zeros(8,np.int32);wt=np.empty(8,np.float64);wa=np.empty((8,B,10),np.int64)
   status=l.execute(c,mode,B,len(warm),q.ctypes.data,warm.ctypes.data,wt.ctypes.data,wa.ctypes.data)
   if status:raise RuntimeError(('warm failed',name,B,status))
   status=l.execute(c,mode,B,len(starts),q.ctypes.data,starts.ctypes.data,times.ctypes.data,ans.ctypes.data)
   if status:raise RuntimeError(('run failed',name,B,status))
   assert l.stop(c,mode)==0
   aa=ans.reshape(1024,10).copy()
   if ref is None:ref=aa.copy()
   agree=float(np.mean([set(a)==set(b) for a,b in zip(aa,ref)]));rec=np.array([len(set(a)&set(b))/10 for a,b in zip(aa,gt)])
   assert agree==1.,(name,B,agree);assert rec.mean()>=.95
   row=dict(batch=B,method=name,repeat=rep,setup_us=init.value,mean_us=float(times.mean()),p50_us=float(np.percentile(times,50)),p95_us=float(np.percentile(times,95)),times_us=times.tolist(),recall=float(rec.mean()),agreement=agree)
   rows.append(row);print(name,B,rep,row['mean_us'],flush=True);Path('queue_results.json').write_text(json.dumps(dict(rows=rows,scope='Real frozen IVF rerank candidates; BF16 storage FP32 accumulation; CPU query+descriptor to CPU result IDs, candidate vectors resident. Candidate producer/storage excluded; ordinary and Graph native C++ same dot/top10 device functions. Persistent queue uses mapped input/output and counts their cost.'),indent=2))
print('COMPLETE',flush=True)
