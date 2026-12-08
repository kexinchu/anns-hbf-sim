import sys,json,ctypes as C,gc,time
from pathlib import Path
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
import bench_direct as m
P=Path('/home/kec23008/hbf-compute-read-crossover-2026-11-23')
d=m.np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/queries4096.npz');queries=d['queries'];gt=d['gt']
m.cl=m.bind('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so');m.cl.set_carveout.argtypes=[C.c_int];m.cl.set_carveout(50)
m.originalID=m.ID;m.originalO=m.O
m.X=None;sys.modules['experiment'].X=None;gc.collect();m.cp.get_default_memory_pool().free_all_blocks();m.cp.get_default_memory_pool().set_limit(size=1600*1024**2)
m.bounds=[(int(m.offsets[g]),int(m.offsets[g+256]) if g+256<4096 else 10000000) for g in range(0,4096,256)]
m.stage=m.cp.empty((max(b-a for a,b in m.bounds)+512,200),m.cp.float32)
s=m.s.replace('B=2048;','B=len(q);')
s=s.replace(' B=len(q);',' global X,ID,O\n B=len(q);')
a=s.index(' ms=cp.where');b=s.index(" func['merge']")
body=s[a:b]
body=body.replace(' ms=cp.where',' counts=allcounts.copy();counts[:group_start]=0;counts[group_start+256:]=0\n ms=cp.where',1)
body=body.replace(' vals=cp.empty(total*10,cp.float32);out=cp.empty(total*10,cp.int64);',' if group_start==0: vals=cp.full(total*10,-cp.inf,cp.float32);out=cp.full(total*10,-1,cp.int64)\n ')
# Scope all subsequent arrays normally; vals/out retain prior groups. Entire list is processed once.
loop=" allcounts=counts;copy_ms=0.;read_bytes=0;peak_live=0;peak_device=0\n for group_start,(lo,hi) in zip(range(0,4096,256),bounds):\n  startcopy=cp.cuda.Event();endcopy=cp.cuda.Event();startcopy.record();stage[:hi-lo].set(host[lo:hi]);endcopy.record();endcopy.synchronize();copy_ms+=cp.cuda.get_elapsed_time(startcopy,endcopy);read_bytes+=(hi-lo)*800\n  X=stage;ID=originalID[lo:hi];O=originalO-lo\n"
loop+='\n'.join(' '+line for line in body.rstrip().split('\n'))+'\n'
loop+='  peak_live=max(peak_live,cp.get_default_memory_pool().used_bytes());peak_device=max(peak_device,cp.cuda.runtime.memGetInfo()[1]-cp.cuda.runtime.memGetInfo()[0])\n  del qg,scores\n'
s=s[:a]+loop+s[b:]
s=s.replace('return ans,dict(', 'return ans,dict(copy_ms=copy_ms,read_bytes=read_bytes,compute_endpoint_ms=elapsed-copy_ms,peak_live=peak_live,peak_device=peak_device,')
s=s.replace('scores.nbytes','0').replace('qg.nbytes','0')
# Repeated mark names are diagnostic only; endpoint and copy event sums are authoritative.
exec(s,m.__dict__);P.joinpath('generated_raw.py').write_text(s)
rows=[]
for B in [128,2048]:
 for rep in range(4):
  answers=[]
  for lo in range(0,4096,B):
   m.q=queries[lo:lo+B];ans,r=m.run_cut(1,False,direct_mode=3,chunk=0)
   assert m.np.all((ans>=0)&(ans<10000000))
   answers.append(ans);r.update(batch=B,rep=rep,offset=lo);rows.append(r)
  aa=m.np.concatenate(answers);ref=m.np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/reference_answers.npy')
  agree=float(m.np.mean([set(x)==set(y) for x,y in zip(aa,ref)]));assert agree==1.,agree
  m.np.save(P/f'raw_B{B}_answers.npy',aa)
  print(B,rep,'wall/copy/compute',*[float(m.np.mean([r[k] for r in rows if r['batch']==B and r['rep']==rep])) for k in ['wall_ms','copy_ms','compute_endpoint_ms']], 'agreement',agree,flush=True)
  P.joinpath('raw_results.json').write_text(json.dumps(rows,indent=2))
print('COMPLETE',flush=True)
