import sys,json,ctypes as C,gc
from pathlib import Path
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
import bench_direct as m
P=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20')
d=m.np.load(P/'queries4096.npz');queries=d['queries'];gt=d['gt']
m.cl=m.bind('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so');m.cl.set_carveout.argtypes=[C.c_int];m.cl.set_carveout(50)
assert 'B=2048;' in m.s
exec(m.s.replace('B=2048;','B=len(q);'),m.__dict__)
rows=[];reference=None
for B in [2048,64,128,256,512,1024,4096]:
 gc.collect();m.cp.get_default_memory_pool().free_all_blocks()
 m.q=queries[:B]
 for _ in range(2):m.run_cut(1,False,direct_mode=3,chunk=0)
 for rep in range(6):
  answers=[]
  for lo in range(0,4096,B):
   m.q=queries[lo:lo+B];ans,r=m.run_cut(1,False,direct_mode=3,chunk=0)
   recall=float(m.np.mean([len(set(a)&set(b))/10 for a,b in zip(ans,gt[lo:lo+B])]))
   agreement=None if reference is None else float(m.np.mean([set(a)==set(b) for a,b in zip(ans,reference[lo:lo+B])]))
   assert r['gpu_live_bytes']<32*1024**3
   if agreement is not None:assert agreement==1.,(B,lo,agreement)
   r.update(batch=B,rep=rep,query_offset=lo,recall=recall,set_agreement=agreement,reserved_bytes=m.cp.get_default_memory_pool().total_bytes())
   rows.append(r);answers.append(ans)
  aa=m.np.concatenate(answers)
  if reference is None:reference=aa.copy();m.np.save(P/'reference_answers.npy',reference)
  m.np.save(P/f'grouped_B{B}_answers.npy',aa)
  P.joinpath('grouped_results.json').write_text(json.dumps(rows,indent=2))
  rr=[r for r in rows if r['batch']==B and r['rep']==rep];print(B,rep,m.np.mean([r['wall_ms'] for r in rr]),flush=True)
print('COMPLETE',flush=True)
