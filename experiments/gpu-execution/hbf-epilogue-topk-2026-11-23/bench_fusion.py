import sys,hashlib
from pathlib import Path
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
import bench_direct as b
from bench_direct import *
DEST=Path('/home/kec23008/hbf-epilogue-topk-2026-11-23')
cp.get_default_memory_pool().set_limit(size=30*1024**3)
base=b.bind('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so');base.set_carveout.argtypes=[C.c_int];base.set_carveout(50)
fused={n:b.bind(DEST/('lib'+n+'.so')) for n in ['faiss','distributed','immediate']}
for lib in fused.values():lib.set_carveout.argtypes=[C.c_int];lib.set_carveout(50)
def run(name):
 if name=='baseline':b.cl=base;return b.run_cut(1,False,direct_mode=3,chunk=0)
 if name=='split128':b.cl=base;return b.run_cut(1,False,direct_mode=3,chunk=128)
 if name=='recompiled':b.cl=fused['immediate'];return b.run_cut(1,False,direct_mode=3,chunk=0)
 b.cl=fused[name];return b.run_cut(1,True,chunk=128)
def validate(ans):
 rec=float(np.mean([len(set(a)&set(g))/10 for a,g in zip(ans,gt)]));ag=float(np.mean([set(a)==set(r) for a,r in zip(ans,ref)]))
 assert ag==1 and rec>=.95,(rec,ag)
 return dict(recall=rec,agreement=ag)
def one(name):
 ans,r=run(name);r.update(name=name,**validate(ans));assert r['gpu_live_bytes']<32*1024**3;return ans,r
if __name__=='__main__':
 tune=[]
 for name in ['baseline','split128','faiss','distributed','immediate']:
  for _ in range(2):one(name)
  for rep in range(4):
   ans,r=one(name);r.update(repeat=rep);tune.append(r)
  print('TUNE',name,[(r['wall_ms'],r['stages_ms']) for r in tune[-1:]],flush=True)
 DEST.joinpath('tuning.json').write_text(json.dumps(tune,indent=2))
 chosen=min(fused,key=lambda n:np.mean([r['wall_ms'] for r in tune if r['name']==n]))
 DEST.joinpath('chosen.json').write_text(json.dumps(dict(fused=chosen),indent=2))
 rows=[]
 for rep in range(12):
  jobs=['baseline','split128',chosen]
  for name in jobs if rep%2==0 else jobs[::-1]:
   ans,r=one(name);r.update(repeat=rep);rows.append(r);np.save(DEST/('answers_'+name+'.npy'),ans)
  DEST.joinpath('results.json').write_text(json.dumps(rows,indent=2));print('PAIRED',rep,[(r['name'],r['wall_ms']) for r in rows[-3:]],flush=True)
 print('COMPLETE',flush=True)
