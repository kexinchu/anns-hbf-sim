def run_cut(cfg,fuse,pad=False,refresh=False,bucket=None,selector=-1,direct_mode=-1,chunk=1024,api_algo=-1):
 B=2048;bm,bn,wm,wn=configs[cfg];sb=chunk;marks=[];wall=time.perf_counter_ns()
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
 tiles=cp.ones_like(S) if sb==0 else (S+sb-1)//sb;pd=cp.empty(B*256+1,cp.int64);pd[0]=0;cp.cumsum(tiles[routes.ravel()],out=pd[1:]);qo=pd[::256]*10;total=int(pd[-1].get());chunks=(int(cp.max(cp.diff(qo)).get())+1023)//1024
 vals=cp.empty(total*10,cp.float32);out=cp.empty(total*10,cp.int64);cv=cp.empty((B,chunks,10),cp.float32);ci=cp.empty((B,chunks,10),cp.int64);fv=cp.empty((B,10),cp.float32);fi=cp.empty((B,10),cp.int64);mo=cp.arange(B+1,dtype=cp.int64)*(chunks*10)
 tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(((ms+bm-1)//bm).astype(cp.int64)*((ns+bn-1)//bn),out=tasks[1:]);nt=int(tasks[-1].get())
 rp=1 if direct_mode==6 else (8 if direct_mode>=5 else 4);stasks=cp.empty_like(tasks);stasks[0]=0;cp.cumsum((counts if selector in (1,2) else (counts+rp-1)//rp)*tiles,out=stasks[1:]);snt=int(stasks[-1].get())
 a=A(*[ptr(z) for z in [X,qg,scores,vals,out,S,O,ID,tasks,pd,qp,sp,counts,pairs,ms,ns]],B)
 tasksets=[(cfg,tasks,nt)];issued=nt*bm*bn*400
 if bucket is not None:
  opts,weights=bucket;costs=cp.stack([((ms+configs[c][0]-1)//configs[c][0]).astype(cp.float32)*((ns+configs[c][1]-1)//configs[c][1])*configs[c][0]*configs[c][1]*w for c,w in zip(opts,weights)])
  choice=cp.argmin(costs,axis=0);tasksets=[];issued=0
  for i,c in enumerate(opts):
   m,n,_,_=configs[c];t=cp.empty_like(tasks);t[0]=0;cp.cumsum(cp.where(choice==i,((ms+m-1)//m).astype(cp.int64)*((ns+n-1)//n),0),out=t[1:]);nlaunch=int(t[-1].get());tasksets.append((c,t,nlaunch));issued+=nlaunch*m*n*400
 packed=cp.empty((total,1024),cp.float32) if api_algo>=0 else None
 api_indices=cp.empty(total*10,cp.int32) if api_algo>=0 else None
 mark('group_pack_prepare')
 for c,t,nlaunch in tasksets:
  if nlaunch:a.tasks=ptr(t);check(cl.launch(c,int(fuse),nlaunch,C.byref(a),cp.cuda.get_current_stream().ptr))
 mark('gemm')
 if not fuse:
  a.tasks=ptr(stasks)
  if api_algo>=0:
   check(pack.layout_launch(0,snt,C.byref(a),ptr(packed),ptr(api_indices),cp.cuda.get_current_stream().ptr));mark('score_pack')
   check(api.api_select(handle,ptr(packed),ptr(vals),ptr(api_indices),total,1024,api_algo));mark('local_top10')
   check(pack.layout_launch(1,snt,C.byref(a),ptr(packed),ptr(api_indices),cp.cuda.get_current_stream().ptr));mark('id_map')
  else:
   check(sel.select_new(0,snt,C.byref(a),cp.cuda.get_current_stream().ptr));mark('local_top10')
 func['merge']((B,chunks),(256,),(vals,out,qo,cv,ci,chunks,1024));func['merge']((B,1),(256,),(cv,ci,mo,fv,fi,1,chunks*10));mark('global_merge');ans=cp.asnumpy(fi);mark('result_transfer');cp.cuda.runtime.deviceSynchronize();elapsed=(time.perf_counter_ns()-wall)/1e6
 times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}
 work=int(cp.sum(S[routes]).get())*400
 return ans,dict(cfg=cfg,shape=configs[cfg],fuse=fuse,pad=pad,refresh=refresh,wall_ms=elapsed,stages_ms=times,useful_flops=work,logical_gemm_flops=scorecount*400,tile_fma_flops=issued,bucket=bucket,api_algo=api_algo,packed_bytes=0 if packed is None else packed.nbytes,api_scratch_peak=api.scratch_peak(),pool_reserved_bytes=cp.get_default_memory_pool().total_bytes(),selector=selector,direct_mode=direct_mode,chunk=chunk,score_bytes=0 if fuse else scores.nbytes,query_pack_bytes=qg.nbytes,local_top10_bytes=vals.nbytes+out.nbytes,gpu_live_bytes=cp.get_default_memory_pool().used_bytes(),device_free_bytes=cp.cuda.runtime.memGetInfo()[0])

