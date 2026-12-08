import runpy
globals().update({k:v for k,v in runpy.run_path('/home/kec23008/hbf-gemm-issue-2026-11-20/experiment.py',run_name='diagnostic_common').items() if not k.startswith('__')})
exec(s)
for kb in [8,16]:libs['tp'+str(kb)]=bind(ROOT2/('libtp'+str(kb)+'.so'))
rows=[]
def measure(name,ln,cfg,rep):
 global cl
 cl=libs[ln];ans,r=run_cut(cfg,False,selector=0);r.update(name=name,library=ln,repeat=rep,**quality(ans,ref));return ans,r
measure('baseline','baseline',1,-1)
for rep in range(3):_,r=measure('baseline','baseline',1,rep);rows.append(r)
set_layout(True)
for ln in ['tp8','tp16']:
 for cfg in range(6):
  name=ln+'_cfg'+str(cfg);measure(name,ln,cfg,-1);rr=[]
  for rep in range(3):ans,r=measure(name,ln,cfg,rep);rows.append(r);rr.append(r)
  print(name,np.mean([r['wall_ms'] for r in rr]),np.mean([r['stages_ms']['gemm'] for r in rr]),np.mean([r['stages_ms']['group_pack_prepare'] for r in rr]),flush=True)
  ROOT2.joinpath('pack_tuning.json').write_text(json.dumps(rows,indent=2))
best=min({r['name'] for r in rows if r['name']!='baseline'},key=lambda n:np.mean([r['wall_ms'] for r in rows if r['name']==n]));r=next(r for r in rows if r['name']==best);ln=r['library'];cfg=r['cfg']
ROOT2.joinpath('pack_chosen.json').write_text(json.dumps(dict(name=best,library=ln,cfg=cfg),indent=2));print('BEST CANDIDATE',best,flush=True)
final=[]
for rep in range(8):
 for name,libname,c in ([('baseline','baseline',1),('optimized',ln,cfg)] if rep%2==0 else [('optimized',ln,cfg),('baseline','baseline',1)]):
  set_layout(libname!='baseline');measure(name,libname,c,-1);ans,r=measure(name,libname,c,rep);final.append(r);np.save(ROOT2/('pack_'+name+'_answers.npy'),ans);print('paired',rep,name,r['wall_ms'],flush=True)
 ROOT2.joinpath('pack_results.json').write_text(json.dumps(dict(rows=final,repack=repack),indent=2))
print('COMPLETE',flush=True)
