import sys,subprocess
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from accepted import *
ROOT2=Path('/home/kec23008/hbf-gemm-issue-2026-11-20')
exec(s)
cl=libs['baseline'];rows=[];layout=False;repack=[]
for kb in [8,16,32]:libs['t'+str(kb)]=bind(ROOT2/('libt'+str(kb)+'.so'))
def set_layout(transposed):
 global layout
 if layout==transposed:return
 start=time.perf_counter();maxscratch=0
 for off,n in zip(offsets,sizes):
  off=int(off);n=int(n)
  if not n:continue
  block=host[off:off+n].reshape(-1)
  temp=(block.reshape(n,200).T if transposed else block.reshape(200,n).T).copy()
  maxscratch=max(maxscratch,temp.nbytes);block[:]=temp.ravel()
 del temp
 X.set(host);cp.cuda.runtime.deviceSynchronize();layout=transposed
 repack.append(dict(transposed=transposed,offline_seconds=time.perf_counter()-start,max_host_scratch_bytes=maxscratch,index_bytes=X.nbytes))
def one(name,ln,cfg,rep):
 global cl
 cl=libs[ln];ans,r=run_cut(cfg,False,selector=0);r.update(name=name,library=ln,repeat=rep,**quality(ans,ref));r['tile_fma_flops']*=((200+(int(ln[1:]) if ln.startswith('t') else 8)-1)//(int(ln[1:]) if ln.startswith('t') else 8))*(int(ln[1:]) if ln.startswith('t') else 8)/200
 assert r['gpu_live_bytes']<32*1024**3
 return ans,r
if __name__=='__main__':
 monout=open(ROOT2/'clocks.csv','w');mon=subprocess.Popen(['nvidia-smi','-i','1','--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu','--format=csv','-lms','100'],stdout=monout,stderr=subprocess.STDOUT)
 try:
  one('baseline','baseline',1,-1)
  for rep in range(3):_,r=one('baseline','baseline',1,rep);rows.append(r)
  set_layout(True)
  for ln in ['t8','t16','t32']:
   for cfg in range(6):
    name=ln+'_cfg'+str(cfg);one(name,ln,cfg,-1);rr=[]
    for rep in range(3):ans,r=one(name,ln,cfg,rep);rows.append(r);rr.append(r)
    np.save(ROOT2/(name+'_answers.npy'),ans);print(name,np.mean([r['wall_ms'] for r in rr]),np.mean([r['stages_ms']['gemm'] for r in rr]),flush=True)
    ROOT2.joinpath('tuning.json').write_text(json.dumps(dict(rows=rows,repack=repack),indent=2))
  candidates={r['name']:(r['library'],r['cfg']) for r in rows};best=min(candidates,key=lambda n:np.mean([r['wall_ms'] for r in rows if r['name']==n]));ln,cfg=candidates[best]
  ROOT2.joinpath('chosen.json').write_text(json.dumps(dict(name=best,library=ln,cfg=cfg),indent=2));print('CHOSEN',best,flush=True)
  final=[]
  for rep in range(8):
   for name,libname,c in ([('baseline','baseline',1),('optimized',ln,cfg)] if rep%2==0 else [('optimized',ln,cfg),('baseline','baseline',1)]):
    set_layout(libname!='baseline');one(name,libname,c,-1)
    ans,r=one(name,libname,c,rep);final.append(r);np.save(ROOT2/('final_'+name+'_answers.npy'),ans);print('paired',rep,name,r['wall_ms'],flush=True)
   ROOT2.joinpath('results.json').write_text(json.dumps(dict(rows=final,repack=repack,scope='Same logical index and bytes; offline in-place list-local transpose excluded like baseline offline packing; query packing charged; new exact top-k unchanged'),indent=2))
 finally:
  mon.terminate();mon.wait();monout.close()
 print('COMPLETE',flush=True)
