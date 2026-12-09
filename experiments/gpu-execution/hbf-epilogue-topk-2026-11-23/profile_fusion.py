from bench_fusion import *
chosen=json.loads((DEST/'chosen.json').read_text())['fused']
if len(sys.argv)>1:
 name=sys.argv[1]
 if name=='fused':name=chosen
 for _ in range(3):
  ans,r=one(name);print(name,r['wall_ms'],r['recall'],flush=True)
else:
 for _ in range(2):
  for name in ['baseline','split128',chosen]:one(name)
 cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.start()
 for rep in range(2):
  for name in ['baseline','split128',chosen]:
   cp.cuda.nvtx.RangePush(name+'_B2048_'+str(rep));ans,r=run(name);cp.cuda.nvtx.RangePop()
   print(name,r['wall_ms'],validate(ans),flush=True)
 cp.cuda.profiler.stop()
