from pathlib import Path
P=Path('/home/kec23008/hbf-gpu-endtoend-2026-11-19')
original=P.joinpath('run.py').read_text().split('# Warm compilation')[0]
exec(original)
# Same endpoint functions and input data as the last run. A split cuBLAS diagnostic is additional to the optimized interleaved baseline.
ss=original[original.index('def run('):].replace('def run(','def run_split(',1)
select_line="   func['select_scores']((g,m,(n+127)//128),(32,),(scores[s:],gl[p:],counts,pairs,S,O,ID,pd,vals,out,B,m,n))"
assert select_line in ss
ss=ss.replace(select_line,'')
ss=ss.replace("  mark('gemm_local_top10');padded_pairs", "  mark('gemm')\n  for b in np.flatnonzero(hc):\n   m,n,g=int(ms[b]),int(ns[b]),int(hc[b]);p=int(bo[b]);s=int(so[b])\n"+select_line+"\n  mark('local_top10');padded_pairs")
exec(ss)
cl=C.CDLL('./libcutlass_topk.so')
class A(C.Structure):
 _fields_=[(n,C.c_void_p) for n in ['x','q','scores','vals','out','sizes','off','ids','tasks','pd','qp','sp','count','pairs','ms','ns']]+[('B',C.c_int)]
cl.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
cl.select_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
cl.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p]
configs=[(32,128,16,64),(64,128,32,64),(128,128,32,64),(64,256,32,64),(32,128,16,32),(64,128,16,64)]
def check(code):
 if code:raise RuntimeError('CUDA status '+str(code))
def ptr(x):return None if x is None else x.data.ptr

def run_cut(cfg,fuse,pad=False,refresh=False):
 B=2048;bm,bn,wm,wn=configs[cfg];marks=[];wall=time.perf_counter_ns()
 def mark(name):
  e=cp.cuda.Event();e.record();marks.append((name,e))
 mark('start')
 if refresh:X.set(host)
 Q=cp.asarray(q);mark('input_transfer');routes=cp.empty((B,256),cp.int64);cd=cp.empty((B,256),cp.float32)
 coarse.search_c(B,faiss.cast_integer_to_float_ptr(Q.data.ptr),256,faiss.cast_integer_to_float_ptr(cd.data.ptr),faiss.cast_integer_to_idx_t_ptr(routes.data.ptr));mark('coarse_route')
 counts=cp.zeros(4096,cp.int32);pairs=cp.empty((4096,B),cp.int32);func['group'](((B*256+255)//256,),(256,),(routes,counts,pairs,B))
 ms=cp.where(counts>0,1<<cp.ceil(cp.log2(cp.maximum(counts,1))).astype(cp.int32),0) if pad else counts
 ns=((S+511)//512*512).astype(cp.int32) if pad else S.astype(cp.int32)
 qp=cp.empty(4097,cp.int64);qp[0]=0;cp.cumsum(ms,out=qp[1:]);sp=cp.empty_like(qp);sp[0]=0;cp.cumsum(ms.astype(cp.int64)*ns,out=sp[1:])
 qg=cp.empty((int(qp[-1].get()),200),cp.float32);scorecount=int(sp[-1].get());scores=None if fuse else cp.empty(scorecount,cp.float32)
 check(cl.pack_launch(ptr(Q),ptr(qg),ptr(counts),ptr(pairs),ptr(ms),ptr(qp),B,cp.cuda.get_current_stream().ptr))
 tiles=(S+bn-1)//bn;pd=cp.empty(B*256+1,cp.int64);pd[0]=0;cp.cumsum(tiles[routes.ravel()],out=pd[1:]);qo=pd[::256]*10;total=int(pd[-1].get());chunks=(int(cp.max(cp.diff(qo)).get())+1023)//1024
 vals=cp.empty(total*10,cp.float32);out=cp.empty(total*10,cp.int64);cv=cp.empty((B,chunks,10),cp.float32);ci=cp.empty((B,chunks,10),cp.int64);fv=cp.empty((B,10),cp.float32);fi=cp.empty((B,10),cp.int64);mo=cp.arange(B+1,dtype=cp.int64)*(chunks*10)
 tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(((ms+bm-1)//bm).astype(cp.int64)*((ns+bn-1)//bn),out=tasks[1:]);nt=int(tasks[-1].get())
 stasks=cp.empty_like(tasks);stasks[0]=0;cp.cumsum(((counts+3)//4)*tiles,out=stasks[1:]);snt=int(stasks[-1].get())
 a=A(*[ptr(z) for z in [X,qg,scores,vals,out,S,O,ID,tasks,pd,qp,sp,counts,pairs,ms,ns]],B)
 mark('group_pack_prepare');check(cl.launch(cfg,int(fuse),nt,C.byref(a),cp.cuda.get_current_stream().ptr));mark('gemm_fused_top10' if fuse else 'gemm')
 if not fuse:
  a.tasks=ptr(stasks);check(cl.select_launch(bn,snt,C.byref(a),cp.cuda.get_current_stream().ptr));mark('local_top10')
 func['merge']((B,chunks),(256,),(vals,out,qo,cv,ci,chunks,1024));func['merge']((B,1),(256,),(cv,ci,mo,fv,fi,1,chunks*10));mark('global_merge');ans=cp.asnumpy(fi);mark('result_transfer');cp.cuda.runtime.deviceSynchronize();elapsed=(time.perf_counter_ns()-wall)/1e6
 times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}
 work=int(cp.sum(S[routes]).get())*400
 return ans,dict(cfg=cfg,shape=configs[cfg],fuse=fuse,pad=pad,refresh=refresh,wall_ms=elapsed,stages_ms=times,useful_flops=work,logical_gemm_flops=scorecount*400,tile_fma_flops=nt*bm*bn*400,score_bytes=0 if fuse else scores.nbytes,query_pack_bytes=qg.nbytes,local_top10_bytes=vals.nbytes+out.nbytes,gpu_live_bytes=cp.get_default_memory_pool().used_bytes(),device_free_bytes=cp.cuda.runtime.memGetInfo()[0])

def quality(ans,ref):
 rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt)]);agree=float(np.mean([set(a)==set(b) for a,b in zip(ans,ref)]));assert agree==1.,agree;assert rec.mean()>=.95
 return dict(recall=float(rec.mean()),good_fraction=float(np.mean(rec>=.9)),set_agreement=agree)

if __name__=='__main__':
 ref,r=run(q,'cublas');tuning=[];best={};results=[]
 for fuse in (False,True):
  for cfg in range(len(configs)):
   ans,r=run_cut(cfg,fuse);qr=quality(ans,ref)
   tt=[]
   for rep in range(2):_,r=run_cut(cfg,fuse);tt.append(r['wall_ms'])
   tuning.append(dict(cfg=cfg,fuse=fuse,wall_ms=tt,quality=qr));print('tune',cfg,fuse,tt,flush=True)
  best[fuse]=min([r for r in tuning if r['fuse']==fuse],key=lambda r:np.mean(r['wall_ms']))['cfg']
 Path('tuning.json').write_text(json.dumps(dict(tuning=tuning,best=best),indent=2));print('best',best,flush=True)
 # Padding has additional CuPy kernels. Warm them too; do not charge one-time JIT as padding cost.
 ans,_=run_cut(best[False],False,True);quality(ans,ref)
 jobs=['cublas','cublas_split','cut_exact','cut_padded','cut_fused','cut_same_mainloop_unfused']
 for refresh in (False,True):
  for rep in range(3):
   for job in (jobs if rep%2==0 else jobs[::-1]):
    if job=='cublas':ans,r=run(q,'cublas',refresh)
    elif job=='cublas_split':ans,r=run_split(q,'cublas',refresh)
    else:
     cfg=best[True] if job in ['cut_fused','cut_same_mainloop_unfused'] else best[False]
     ans,r=run_cut(cfg,job=='cut_fused',job=='cut_padded',refresh)
    r.update(job=job,repeat=rep,refresh=refresh,**quality(ans,ref));results.append(r);np.save('answers_'+job+'.npy',ans);print('result',job,refresh,rep,r['wall_ms'],flush=True)
   Path('results.json').write_text(json.dumps(dict(rows=results,tuning=tuning,best=best,scope='B2048 same content-deduplicated test/index, FP32 SIMT, ordinary CPU-query to CPU-result endpoint. 32GiB budget. Refresh includes full8GB pinned host index H2D.'),indent=2))
 print('COMPLETE',flush=True)
