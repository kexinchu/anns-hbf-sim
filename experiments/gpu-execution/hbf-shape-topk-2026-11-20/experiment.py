from pathlib import Path
ROOT=Path('/home/kec23008/hbf-shape-topk-2026-11-20')
exec(Path('bench_final.py').read_text().split('bestbn=json.load')[0])
configs.extend([(32,64,16,32),(64,64,32,32),(16,128,16,32),(64,128,16,32)])
def bind(path):
 z=C.CDLL(str(path));z.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.select_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p];return z
libs={'baseline':bind('./libcutlass_occupancy.so'),'direct4':bind(ROOT/'libdirect4.so'),'direct6':bind(ROOT/'libdirect6.so')}
sel=C.CDLL(str(ROOT/'libselection.so'));sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
s=Path('bench.py').read_text();s=s[s.index('def run_cut('):s.index('def quality(')]
s=s.replace('refresh=False):','refresh=False,bucket=None,selector=-1):')
s=s.replace(';marks=[];wall=', ';sb=1024;marks=[];wall=').replace('tiles=(S+bn-1)//bn','tiles=(S+sb-1)//sb')
s=s.replace('cp.cumsum(((counts+3)//4)*tiles,out=stasks[1:])','cp.cumsum((counts if selector in (1,2) else (counts+3)//4)*tiles,out=stasks[1:])')
old=" mark('group_pack_prepare');check(cl.launch(cfg,int(fuse),nt,C.byref(a),cp.cuda.get_current_stream().ptr));mark('gemm_fused_top10' if fuse else 'gemm')"
new=""" tasksets=[(cfg,tasks,nt)];issued=nt*bm*bn*400
 if bucket is not None:
  opts,weights=bucket;costs=cp.stack([((ms+configs[c][0]-1)//configs[c][0]).astype(cp.float32)*((ns+configs[c][1]-1)//configs[c][1])*configs[c][0]*configs[c][1]*w for c,w in zip(opts,weights)])
  choice=cp.argmin(costs,axis=0);tasksets=[];issued=0
  for i,c in enumerate(opts):
   m,n,_,_=configs[c];t=cp.empty_like(tasks);t[0]=0;cp.cumsum(cp.where(choice==i,((ms+m-1)//m).astype(cp.int64)*((ns+n-1)//n),0),out=t[1:]);nlaunch=int(t[-1].get());tasksets.append((c,t,nlaunch));issued+=nlaunch*m*n*400
 mark('group_pack_prepare')
 for c,t,nlaunch in tasksets:
  if nlaunch:a.tasks=ptr(t);check(cl.launch(c,int(fuse),nlaunch,C.byref(a),cp.cuda.get_current_stream().ptr))
 mark('gemm')"""
assert old in s;s=s.replace(old,new)
s=s.replace('check(cl.select_launch(bn,snt,C.byref(a),cp.cuda.get_current_stream().ptr))','check(cl.select_launch(sb,snt,C.byref(a),cp.cuda.get_current_stream().ptr) if selector<0 else sel.select_new(selector,snt,C.byref(a),cp.cuda.get_current_stream().ptr))')
s=s.replace('tile_fma_flops=nt*bm*bn*400','tile_fma_flops=issued,bucket=bucket,selector=selector')
exec(s)
ROOT.joinpath('generated_run.py').write_text(s)
ref=np.load('final_answers_cut_exact.npy');tune=[]
def trial(name,libname,cfg=1,selector=-1,bucket=None,reps=3):
 global cl
 cl=libs[libname];ans,r=run_cut(cfg,False,bucket=bucket,selector=selector);quality(ans,ref)
 rr=[]
 for rep in range(reps):
  ans,r=run_cut(cfg,False,bucket=bucket,selector=selector);r.update(name=name,library=libname,repeat=rep,**quality(ans,ref));assert r['gpu_live_bytes']<32*1024**3;rr.append(r)
 np.save(ROOT/('answers_'+name+'.npy'),ans)
 print(name,'wall',np.mean([r['wall_ms'] for r in rr]),'gemm',np.mean([r['stages_ms']['gemm'] for r in rr]),'select',np.mean([r['stages_ms']['local_top10'] for r in rr]),flush=True)
 tune.extend(rr);ROOT.joinpath('tuning.json').write_text(json.dumps(tune,indent=2));return rr
if __name__=='__main__':
 trial('baseline','baseline')
 for libname in ['direct4','direct6']:
  for cfg in range(len(configs)):trial(libname+'_cfg'+str(cfg),libname,cfg)
 fixed=min(tune,key=lambda r:np.mean([x['wall_ms'] for x in tune if x['name']==r['name']]))
 libname=fixed['library'];cfg=fixed['cfg'];print('BEST FIXED',libname,cfg,flush=True)
 for mode in [0,1,2]:trial('selector'+str(mode),libname,cfg,mode)
 # Performance-only shape policy: same library, calibrate per-issued-operation cost.
 grouped={c:[r for r in tune if r['library']==libname and r['cfg']==c and r['selector']==-1] for c in range(len(configs))}
 if libname=='baseline':grouped={1:grouped[1]}
 opts=[c for c,rr in grouped.items() if rr];weights=[np.mean([r['stages_ms']['gemm']/r['tile_fma_flops'] for r in grouped[c]]) for c in opts];weights=[w/min(weights) for w in weights]
 trial('shape_bucket',libname,cfg,bucket=(opts,weights))
 trial('shape_padding_only',libname,cfg,bucket=(opts,[1.]*len(opts)))
 # Freeze choices before paired repeats. Tuning uses timings, never recall labels.
 smode=min([-1,0,1,2],key=lambda m:np.mean([r['stages_ms']['local_top10'] for r in tune if r['library']==libname and r['cfg']==cfg and r['selector']==m and r['bucket'] is None]))
 bucket_best=min([r for r in tune if r['name'] in ['shape_bucket','shape_padding_only'] or (r['library']==libname and r['cfg']==cfg and r['selector']==-1)],key=lambda r:np.mean([x['wall_ms'] for x in tune if x['name']==r['name']]))
 bucket=bucket_best['bucket']
 jobs=[('baseline','baseline',1,-1,None),('gemm_only',libname,cfg,-1,None),('topk_only','baseline',1,smode,None),('bucket_only',libname,cfg,-1,bucket),('combined',libname,cfg,smode,bucket)]
 final=[]
 for rep in range(10):
  for name,ln,c,sm,b in (jobs if rep%2==0 else jobs[::-1]):
   cl=libs[ln];ans,r=run_cut(c,False,bucket=b,selector=sm);r.update(name=name,library=ln,repeat=rep,**quality(ans,ref));assert r['gpu_live_bytes']<32*1024**3;final.append(r);np.save(ROOT/('final_answers_'+name+'.npy'),ans)
  ROOT.joinpath('results.json').write_text(json.dumps(dict(rows=final,jobs=jobs,scope='Same B2048 independent queries and fixed index, 32GiB pool limit; FP32 SIMT; timing-only tuning on these shapes followed by alternating paired repeats, not unseen-shape validation'),indent=2));print('paired',rep,[(r['name'],round(r['wall_ms'],3)) for r in final[-len(jobs):]],flush=True)
 print('COMPLETE',flush=True)
