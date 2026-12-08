def prepare():
 cfg=1;fuse=True;pad=False;refresh=False;bucket=None;selector=-1;direct_mode=3;chunk=0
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
 return locals()
