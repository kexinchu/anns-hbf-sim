import runpy
globals().update(runpy.run_path('/home/kec23008/hbf-list-pipeline-2026-11-20/experiment.py',run_name='pipeline_driver'))
chosen=json.loads((DEST/'chosen.json').read_text());configure(chosen['config'])
high=json.loads((DEST/'priority_chosen.json').read_text())
for _ in range(2):
 for name in ['monolithic','serial','overlap']:one(name,chosen['groups'])
cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.start()
for rep in range(2):
 for name,g,ov,hp in [('monolithic',0,False,False),('serial',chosen['groups'],False,False),('overlap',chosen['groups'],True,False),('priority_serial',high['groups'],False,False),('overlap_high',high['groups'],True,True)]:
  cp.cuda.nvtx.RangePush(name+'_B2048_'+str(rep))
  if name=='monolithic':ans,r=b.run_cut(1,False,direct_mode=3,chunk=0)
  else:ans,r=pipeline(g,ov,hp)
  cp.cuda.nvtx.RangePop()
  print(name,r['wall_ms'],r.get('gemm_sum_ms'),r.get('select_sum_ms'),validate(ans),flush=True)
cp.cuda.profiler.stop()
