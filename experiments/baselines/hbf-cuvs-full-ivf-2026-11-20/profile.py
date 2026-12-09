from bench import *
for _ in range(2):
 ans,r=retrieve();validate(ans);ans,r=full_search();validate(ans)
cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.start()
for rep in range(2):
 for name,fn in [('composed',retrieve),('cuvs_full',full_search)]:
  cp.cuda.nvtx.RangePush(name+'_B2048_'+str(rep));ans,r=fn();cp.cuda.nvtx.RangePop();print('captured',name,r['wall_ms'],validate(ans),flush=True)
cp.cuda.profiler.stop()
print('COMPLETE',flush=True)
