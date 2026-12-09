import runpy
globals().update({k:v for k,v in runpy.run_path('/home/kec23008/hbf-gemm-issue-2026-11-20/experiment.py',run_name='diagnostic_common').items() if not k.startswith('__')})
exec(s)
cache=bind(ROOT2/'libcache.so');cache.set_carveout.argtypes=[C.c_int]
tc=bind(ROOT2/'libtp_cache.so');tc.set_carveout.argtypes=[C.c_int]
def measure(name,transposed,policy,rep):
 global cl
 cl=tc if transposed else cache;cl.set_carveout(policy);cfg=3 if transposed else 1
 ans,r=run_cut(cfg,False,selector=0);r.update(name=name,transposed=transposed,carveout=policy,repeat=rep,**quality(ans,ref));assert r['gpu_live_bytes']<32*1024**3;return ans,r
rows=[]
for rep in range(12):
 groups=[False,True] if rep%2==0 else [True,False]
 for transposed in groups:
  set_layout(transposed)
  for policy in ([100,50] if rep%2==0 else [50,100]):
   name=('transpose' if transposed else 'original')+'_'+str(policy)
   measure(name,transposed,policy,-1)
   ans,r=measure(name,transposed,policy,rep);rows.append(r);np.save(ROOT2/('accepted_'+name+'.npy'),ans);print('paired',rep,name,r['wall_ms'],r['stages_ms']['gemm'],flush=True)
 ROOT2.joinpath('final_results.json').write_text(json.dumps(dict(rows=rows,repack=repack,scope='2x2 layout/cache factorial; all paths new exact top-k, B2048, same semantic index, candidate set, FP32 and allocation budget; index repacking offline and query packing included'),indent=2))
print('COMPLETE',flush=True)
