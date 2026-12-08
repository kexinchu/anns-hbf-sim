import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from experiment import *
OUT=Path('/home/kec23008/hbf-official-topk-2026-11-20')
sel=C.CDLL(str(ROOT/'libselection_scalar.so'));sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
official=C.CDLL(str(OUT/'libdirect.so'));official.direct_select.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
cl=libs['baseline']
s=s.replace('refresh=False,bucket=None,selector=-1):','refresh=False,bucket=None,selector=-1,direct_mode=-1,chunk=1024):').replace(';sb=1024;', ';sb=chunk;')
s=s.replace('tiles=(S+sb-1)//sb','tiles=cp.ones_like(S) if sb==0 else (S+sb-1)//sb')
s=s.replace('stasks=cp.empty_like(tasks);','rp=1 if direct_mode==6 else (8 if direct_mode>=5 else 4);stasks=cp.empty_like(tasks);').replace('(counts+3)//4','(counts+rp-1)//rp')
old='check(cl.select_launch(sb,snt,C.byref(a),cp.cuda.get_current_stream().ptr) if selector<0 else sel.select_new(selector,snt,C.byref(a),cp.cuda.get_current_stream().ptr))'
assert old in s
s=s.replace(old,'check(official.direct_select(direct_mode,chunk,snt,C.byref(a),cp.cuda.get_current_stream().ptr) if direct_mode>=0 else (cl.select_launch(sb,snt,C.byref(a),cp.cuda.get_current_stream().ptr) if selector<0 else sel.select_new(selector,snt,C.byref(a),cp.cuda.get_current_stream().ptr)))')
s=s.replace('bucket=bucket,selector=selector','bucket=bucket,selector=selector,direct_mode=direct_mode,chunk=chunk')
exec(s);OUT.joinpath('generated_run.py').write_text(s)
names=['faiss_q2','faiss_q4','cuvs_filtered32','cuvs_distributed32','cuvs_immediate32','cuvs_filtered16','cuvs_distributed_block16','cuvs_immediate16']
if __name__=='__main__':
 tune=[]
 for mode in range(8):
  for chunk in [512,1024,2048,0]:
   ans,r=run_cut(1,False,direct_mode=mode,chunk=chunk);quality(ans,ref)
   for rep in range(3):
    ans,r=run_cut(1,False,direct_mode=mode,chunk=chunk);r.update(name=names[mode],repeat=rep,**quality(ans,ref));tune.append(r)
   print('tune',names[mode],chunk,'wall',np.mean([x['wall_ms'] for x in tune[-3:]]),'select',np.mean([x['stages_ms']['local_top10'] for x in tune[-3:]]),flush=True);OUT.joinpath('tuning.json').write_text(json.dumps(tune,indent=2))
 chosen=[]
 for family,valid in [('faiss',range(2)),('cuvs',range(2,8))]:
  best=min([(m,c) for m in valid for c in [512,1024,2048,0]],key=lambda mc:np.mean([r['wall_ms'] for r in tune if r['direct_mode']==mc[0] and r['chunk']==mc[1]]));chosen.append((family,best[0],best[1],-1))
 jobs=[('old_custom',-1,1024,-1),('cached_custom',-1,1024,0)]+chosen
 # Also retain same1024 chunk bests so algorithm replacement is not conflated with granularity.
 for family,valid in [('faiss1024',range(2)),('cuvs1024',range(2,8))]:
  m=min(valid,key=lambda m:np.mean([r['wall_ms'] for r in tune if r['direct_mode']==m and r['chunk']==1024]));jobs.append((family,m,1024,-1))
 for name,m,c,sm in jobs:ans,r=run_cut(1,False,direct_mode=m,chunk=c,selector=sm);quality(ans,ref)
 rows=[]
 for rep in range(12):
  for name,m,c,sm in (jobs if rep%2==0 else jobs[::-1]):
   ans,r=run_cut(1,False,direct_mode=m,chunk=c,selector=sm);r.update(name=name,repeat=rep,**quality(ans,ref));assert r['gpu_live_bytes']<32*1024**3;rows.append(r);np.save(OUT/('answers_'+name+'.npy'),ans)
  OUT.joinpath('results.json').write_text(json.dumps(dict(rows=rows,jobs=jobs),indent=2));print('paired',rep,[(x['name'],round(x['wall_ms'],3)) for x in rows[-len(jobs):]],flush=True)
 print('COMPLETE',flush=True)
