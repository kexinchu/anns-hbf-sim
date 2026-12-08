from bench_threshold import *
chosen=json.loads((DEST/'chosen.json').read_text());n=chosen['seed_n'];cap=chosen['capacity']
names=['baseline','old_fused','postfilter','threshold']
if len(sys.argv)>1:
 for _ in range(3):
  ans,r=one(sys.argv[1],n,cap);print(r,flush=True)
else:
 for _ in range(2):
  for name in names:one(name,n,cap)
 cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.start()
 for rep in range(2):
  for name in names:
   cp.cuda.nvtx.RangePush(name+'_B2048_'+str(rep))
   ans,r=new_run(n,cap,post=name=='postfilter') if name in ('threshold','postfilter') else old.run('baseline' if name=='baseline' else 'immediate')
   cp.cuda.nvtx.RangePop();print(name,r['wall_ms'],old.validate(ans),flush=True)
 cp.cuda.profiler.stop()
