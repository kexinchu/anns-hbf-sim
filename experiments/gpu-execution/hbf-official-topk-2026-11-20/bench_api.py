import sys
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
from bench_direct import *
cp.get_default_memory_pool().set_limit(size=23*1024**3)
api=C.CDLL(str(OUT/'libcuvs_api.so'));api.make_handle.argtypes=[C.c_void_p];api.make_handle.restype=C.c_void_p;api.api_select.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_longlong,C.c_int,C.c_int];api.scratch_peak.restype=C.c_ulonglong
handle=api.make_handle(cp.cuda.get_current_stream().ptr)
pack=C.CDLL(str(OUT/'libpack.so'));pack.layout_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p,C.c_void_p,C.c_void_p]
s=s.replace('direct_mode=-1,chunk=1024):','direct_mode=-1,chunk=1024,api_algo=-1):')
s=s.replace(" mark('group_pack_prepare')", " packed=cp.empty((total,1024),cp.float32) if api_algo>=0 else None\n api_indices=cp.empty(total*10,cp.int32) if api_algo>=0 else None\n mark('group_pack_prepare')")
start=s.index(' if not fuse:');end=s.index(" func['merge']",start)
s=s[:start]+''' if not fuse:
  a.tasks=ptr(stasks)
  if api_algo>=0:
   check(pack.layout_launch(0,snt,C.byref(a),ptr(packed),ptr(api_indices),cp.cuda.get_current_stream().ptr));mark('score_pack')
   check(api.api_select(handle,ptr(packed),ptr(vals),ptr(api_indices),total,1024,api_algo));mark('local_top10')
   check(pack.layout_launch(1,snt,C.byref(a),ptr(packed),ptr(api_indices),cp.cuda.get_current_stream().ptr));mark('id_map')
  else:
   check(sel.select_new(0,snt,C.byref(a),cp.cuda.get_current_stream().ptr));mark('local_top10')
'''+s[end:]
s=s.replace('bucket=bucket,selector=selector','bucket=bucket,api_algo=api_algo,packed_bytes=0 if packed is None else packed.nbytes,api_scratch_peak=api.scratch_peak(),pool_reserved_bytes=cp.get_default_memory_pool().total_bytes(),selector=selector')
exec(s);OUT.joinpath('generated_api_run.py').write_text(s)
if __name__=='__main__':
 tuning=[]
 for algo in range(9):
  ans,r=run_cut(1,False,api_algo=algo);quality(ans,ref)
  for rep in range(3):
   ans,r=run_cut(1,False,api_algo=algo);r.update(name='api_'+str(algo),repeat=rep,**quality(ans,ref));assert r['pool_reserved_bytes']+r['api_scratch_peak']<31*1024**3;tuning.append(r)
  print('tune',algo,'wall',np.mean([r['wall_ms'] for r in tuning[-3:]]),'selection',np.mean([r['stages_ms']['local_top10'] for r in tuning[-3:]]),'scratch',r['api_scratch_peak'],flush=True);OUT.joinpath('api_tuning.json').write_text(json.dumps(tuning,indent=2))
 best=min(range(9),key=lambda a:np.mean([r['wall_ms'] for r in tuning if r['api_algo']==a]));jobs=[('cached_custom',-1),('cuvs_api_auto',0),('cuvs_api_best',best)];rows=[]
 for rep in range(10):
  for name,algo in (jobs if rep%2==0 else jobs[::-1]):
   ans,r=run_cut(1,False,api_algo=algo);r.update(name=name,repeat=rep,**quality(ans,ref));rows.append(r);np.save(OUT/('answers_'+name+'.npy'),ans)
  OUT.joinpath('api_results.json').write_text(json.dumps(dict(rows=rows,best=best),indent=2));print('paired',rep,[(r['name'],round(r['wall_ms'],3)) for r in rows[-3:]],flush=True)
 print('COMPLETE',flush=True)
