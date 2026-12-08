import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from experiment import *
libs['stripe4']=bind(ROOT/'libstripe4.so')
# Runtime shape bins use actual query counts and immutable list lengths. No labels.
old="opts,weights=bucket;costs=cp.stack([((ms+configs[c][0]-1)//configs[c][0]).astype(cp.float32)*((ns+configs[c][1]-1)//configs[c][1])*configs[c][0]*configs[c][1]*w for c,w in zip(opts,weights)])\n  choice=cp.argmin(costs,axis=0);tasksets=[];issued=0"
new="""opts=bucket['opts'];shapeids=cp.searchsorted(cp.asarray([16,32,64,128,256],dtype=cp.int32),ms)*5+cp.searchsorted(cp.asarray([1024,2048,4096,8192],dtype=cp.int32),ns)
  choice=cp.asarray(bucket['table'],dtype=cp.int32)[shapeids];tasksets=[];issued=0"""
assert old in s;s=s.replace(old,new)
exec(s)
ROOT.joinpath('generated_refine.py').write_text(s)
cl=libs['baseline'];ref=np.load('final_answers_cut_exact.npy')
captured={}
capturecode=s.replace('def run_cut(', 'def capture_run(').replace(" mark('group_pack_prepare')", " captured.update(locals())\n mark('group_pack_prepare')")
exec(capturecode)
ans,_=capture_run(1,False);quality(ans,ref)
counts=captured['counts'];ns=captured['ns'];ms=captured['ms'];aa=captured['a'];st=cp.cuda.get_current_stream().ptr
shapeids=cp.searchsorted(cp.asarray([16,32,64,128,256],dtype=cp.int32),ms)*5+cp.searchsorted(cp.asarray([1024,2048,4096,8192],dtype=cp.int32),ns)
hbins=cp.asnumpy(cp.bincount(shapeids,minlength=30));cal=[];table=[]
cl=libs['stripe4']
for b in range(30):
 if hbins[b]==0:table.append(1);continue
 rr=[]
 for cfg in range(len(configs)):
  bm,bn,_,_=configs[cfg];tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(cp.where(shapeids==b,((ms+bm-1)//bm).astype(cp.int64)*((ns+bn-1)//bn),0),out=tasks[1:]);nt=int(tasks[-1].get())
  if not nt:continue
  aa.tasks=ptr(tasks);check(cl.launch(cfg,0,nt,C.byref(aa),st));tt=[]
  for rep in range(5):
   begin=cp.cuda.Event();end=cp.cuda.Event();begin.record();check(cl.launch(cfg,0,nt,C.byref(aa),st));end.record();end.synchronize();tt.append(cp.cuda.get_elapsed_time(begin,end))
  r=dict(bin=b,lists=int(hbins[b]),cfg=cfg,ms=tt,issued_flops=nt*bm*bn*400);rr.append(r);cal.append(r)
 best=min(rr,key=lambda r:np.mean(r['ms']))['cfg'] if rr else 1;table.append(best);print('bin',b,'lists',int(hbins[b]),'cfg',best,flush=True)
ROOT.joinpath('shape_calibration.json').write_text(json.dumps(dict(rows=cal,table=table),indent=2))
del captured,aa,counts,ns,ms,shapeids,tasks;gc.collect()
opts=sorted(set(table));bucket={'opts':opts,'table':[opts.index(c) for c in table]}
jobs=[('baseline','baseline',1,-1,None),('native_reduce_only','baseline',1,3,None),('shape_only','stripe4',1,-1,bucket),('shape_native_reduce','stripe4',1,3,bucket)]
for name,ln,c,sm,b in jobs:
 cl=libs[ln];ans,r=run_cut(c,False,bucket=b,selector=sm);quality(ans,ref);print('warm',name,r['wall_ms'],flush=True)
rows=[]
for rep in range(12):
 for name,ln,c,sm,b in (jobs if rep%2==0 else jobs[::-1]):
  cl=libs[ln];ans,r=run_cut(c,False,bucket=b,selector=sm);r.update(name=name,library=ln,repeat=rep,**quality(ans,ref));assert r['gpu_live_bytes']<32*1024**3;rows.append(r);np.save(ROOT/('refined_answers_'+name+'.npy'),ans)
 ROOT.joinpath('refined_results.json').write_text(json.dumps(dict(rows=rows,jobs=jobs,scope='Timing calibration per list shape on fixed B2048 workload; freeze before paired repeat validation. Not held-out shape generalization.'),indent=2));print('paired',rep,[(r['name'],round(r['wall_ms'],3)) for r in rows[-len(jobs):]],flush=True)
print('COMPLETE',flush=True)
