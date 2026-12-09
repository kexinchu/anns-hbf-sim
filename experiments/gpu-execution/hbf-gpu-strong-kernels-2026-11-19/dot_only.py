import cupy as cp,numpy as np,json
from pathlib import Path
from kernels import module
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=Path('/home/kec23008/hbf-real-rerank-2026-11-19');mod=module();rows=[]
for B in (1,32,128):
 for fmt in ('fp32','bf16'):
  dx=cp.asarray(np.load(P/(fmt+'.npy'),mmap_mode='r')[:B]);dq=cp.asarray(np.load(R/'refine_inputs/test_queries.npz')['queries'][:B]);soa=cp.ascontiguousarray(dx.transpose(0,2,1));ds=cp.empty((B,1024),cp.float32)
  for name,grid,args in [('scalar_'+fmt+'_aos',(4,B),(dx,dq,ds)),('warp_'+fmt,(128,B),(dx,dq,ds)),('scalar_'+fmt+'_soa',(4,B),(soa,dq,ds))]:
   f=mod.get_function(name);f(grid,(256,),args);cp.cuda.runtime.deviceSynchronize();stream=cp.cuda.Stream(non_blocking=True)
   with stream:
    stream.begin_capture()
    for _ in range(100):f(grid,(256,),args)
    graph=stream.end_capture()
   graph.launch(stream);stream.synchronize();tt=[]
   for _ in range(5):
    a,b=cp.cuda.Event(),cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b)*10)
   us=float(np.mean(tt));rows.append(dict(batch=B,format=fmt,kernel=name,us=us,TFLOPs=B*1024*400/(us*1e6),round_us=tt))
Path('dot_only.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
