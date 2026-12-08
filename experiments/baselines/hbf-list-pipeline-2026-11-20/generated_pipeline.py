def pipeline(groups=8,overlap=False,priority_high=False):
 cfg=1;fuse=False;pad=False;refresh=False;bucket=None;selector=-1;direct_mode=3;chunk=0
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
 qg=cp.empty((int(qp[-1].get()),200),cp.float32);scorecount=int(sp[-1].get());scores=None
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

 # Query-dependent group boundaries and all metadata construction are timed.
 hsp=sp.get();ht=tasks.get();hs=stasks.get()
 bounds=np.unique(np.r_[0,np.searchsorted(hsp,np.linspace(0,int(hsp[-1]),groups+1)[1:-1]),4096]).astype(int)
 capacity=max(int(hsp[hi]-hsp[lo]) for lo,hi in zip(bounds[:-1],bounds[1:]))
 buffers=[cp.empty(capacity,cp.float32),cp.empty(capacity,cp.float32)]
 plans=[]
 for j,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
  ng=int(ht[hi]-ht[lo]);nk=int(hs[hi]-hs[lo])
  if not ng:continue
  tg=cp.asarray(np.clip(ht-ht[lo],0,ng));tk=cp.asarray(np.clip(hs-hs[lo],0,nk));sg=cp.asarray(hsp-hsp[lo])
  ag=A(*[ptr(z) for z in [X,qg,buffers[j%2],vals,out,S,O,ID,tg,pd,qp,sg,counts,pairs,ms,ns]],B)
  ak=A(*[ptr(z) for z in [X,qg,buffers[j%2],vals,out,S,O,ID,tk,pd,qp,sg,counts,pairs,ms,ns]],B)
  plans.append((ag,ak,ng,nk,tg,tk,sg,j%2))
 mark('group_pack_prepare')
 main=cp.cuda.get_current_stream();ready=cp.cuda.Event();ready.record(main)
 gs=compute_stream if overlap else main;ss=(select_stream_high if priority_high else select_stream) if overlap else main
 if overlap:gs.wait_event(ready);ss.wait_event(ready)
 last=[None,None];events=[]
 for ag,ak,ng,nk,tg,tk,sg,slot in plans:
  if overlap and last[slot] is not None:gs.wait_event(last[slot])
  g0=cp.cuda.Event();g1=cp.cuda.Event();s0=cp.cuda.Event();s1=cp.cuda.Event()
  g0.record(gs);check(cl.launch(1,0,ng,C.byref(ag),gs.ptr));g1.record(gs)
  if overlap:ss.wait_event(g1)
  s0.record(ss);check(official.direct_select(3,0,nk,C.byref(ak),ss.ptr));s1.record(ss)
  last[slot]=s1;events.append((g0,g1,s0,s1))
 if overlap:
  for done in last:
   if done is not None:main.wait_event(done)
 mark('gemm_selection_span')
 func['merge']((B,chunks),(256,),(vals,out,qo,cv,ci,chunks,1024));func['merge']((B,1),(256,),(cv,ci,mo,fv,fi,1,chunks*10));mark('global_merge');ans=cp.asnumpy(fi);mark('result_transfer');cp.cuda.runtime.deviceSynchronize();elapsed=(time.perf_counter_ns()-wall)/1e6
 times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}
 work=int(cp.sum(S[routes]).get())*400
 intervals=[dict(g0=cp.cuda.get_elapsed_time(ready,g0),g1=cp.cuda.get_elapsed_time(ready,g1),s0=cp.cuda.get_elapsed_time(ready,s0),s1=cp.cuda.get_elapsed_time(ready,s1)) for g0,g1,s0,s1 in events]
 gsum=sum(v['g1']-v['g0'] for v in intervals);ssum=sum(v['s1']-v['s0'] for v in intervals)
 intersections=sum(max(0,min(g['g1'],s['s1'])-max(g['g0'],s['s0'])) for g in intervals for s in intervals)
 return ans,dict(cfg=cfg,shape=configs[cfg],fuse=fuse,pad=pad,refresh=refresh,wall_ms=elapsed,stages_ms=times,useful_flops=work,logical_gemm_flops=scorecount*400,tile_fma_flops=issued,bucket=bucket,selector=selector,direct_mode=direct_mode,chunk=chunk,score_bytes=sum(x.nbytes for x in buffers),groups=len(plans),overlap=overlap,gemm_sum_ms=gsum,select_sum_ms=ssum,event_overlap_ms=intersections,event_intervals=intervals,query_pack_bytes=qg.nbytes,local_top10_bytes=vals.nbytes+out.nbytes,gpu_live_bytes=cp.get_default_memory_pool().used_bytes(),device_free_bytes=cp.cuda.runtime.memGetInfo()[0])

