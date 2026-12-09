import runpy,os
globals().update({k:v for k,v in runpy.run_path('/home/kec23008/hbf-gemm-issue-2026-11-20/experiment.py',run_name='diagnostic_common').items() if not k.startswith('__')})
exec(s)
if os.environ.get('PROFILE_VARIANT','transpose')=='transpose':
 set_layout(True);cl=bind(ROOT2/'libtp8.so');cfg=3
else:
 cl=bind(ROOT2/'libcache.so');cl.set_carveout.argtypes=[C.c_int];cl.set_carveout(json.loads(ROOT2.joinpath('cache_chosen.json').read_text())['policy']);cfg=1
for _ in range(2):
 ans,r=run_cut(cfg,False,selector=0);quality(ans,ref)
print('COMPLETE',flush=True)
