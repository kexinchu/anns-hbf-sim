import socket,os,time,json,ctypes as C,hashlib,threading,subprocess,gc
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
import numpy as np,cupy as cp,faiss
P=Path(__file__).resolve().parent;BASE=P.parent;prep=json.loads((P/'prepare_complete.json').read_text())
d=np.load(P/'index.npz');ids=d['ids'];sizes=d['sizes'];offsets=d['offsets'];queries=d['queries'];gt=np.load(P/'gt25m.npz')['ids'];N=prep['N'];PAGE=(N*800+4095)//4096
host=np.memmap(prep['packed'],dtype='f4',mode='r',shape=(N+512,200))
cp.get_default_memory_pool().set_limit(size=28*1024**3)
class A(C.Structure):
 _fields_=[(n,C.c_void_p) for n in ['x','q','scores','vals','out','sizes','off','ids','tasks','pd','qp','sp','count','pairs','ms','ns']]+[('B',C.c_int)]
cl=C.CDLL(str(BASE/'hbf-gemm-issue-2026-11-20/libcache.so'));cl.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];cl.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p];cl.set_carveout.argtypes=[C.c_int];cl.set_carveout(50)
official=C.CDLL(str(BASE/'hbf-official-topk-2026-11-20/libdirect.so'));official.direct_select.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
def ptr(x):return x.data.ptr
def check(s):assert s==0,s
mod=cp.RawModule(code=(BASE/'hbf-cutlass-2026-11-19/kernels.cu').read_text(),options=('--std=c++17',));func={n:mod.get_function(n) for n in ['group','merge']}
res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);res.setDefaultNullStreamAllDevices();cfg=faiss.GpuIndexFlatConfig();cfg.device=0;coarse=faiss.GpuIndexFlatIP(res,200,cfg);coarse.add(d['centroids'])
# Two fixed 3 GiB raw slots: raw data are streamed, never whole-corpus GPU resident.
CAP=(3*1024**3//800)-512;raw=[cp.empty((CAP+512,200),'f4') for _ in range(2)];pinned=cp.cuda.alloc_pinned_memory((CAP+512)*800);hstage=np.frombuffer(pinned,'f4',count=(CAP+512)*200).reshape(CAP+512,200)
assert sum(x.nbytes for x in raw)<=8*1024**3
bounds=[0];acc=0
for l,n in enumerate(sizes):
 if acc+int(n)>CAP:bounds.append(l);acc=0
 assert n<=CAP;acc+=int(n)
bounds.append(4096);S=cp.asarray(sizes);stream=cp.cuda.get_current_stream()
(P/'answers').mkdir(exist_ok=True);(P/'traces').mkdir(exist_ok=True)
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'hbf-gemm-issue-2026-11-20/libcache.so',BASE/'hbf-official-topk-2026-11-20/libdirect.so']}
monitor=[];stop=threading.Event()
def sample():
 while not stop.is_set():
  monitor.append(dict(time=time.time(),output=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True).stdout));stop.wait(.5)
thread=threading.Thread(target=sample,daemon=True);thread.start()
def evcall(fn):
 a=cp.cuda.Event();z=cp.cuda.Event();a.record();v=fn();z.record();z.synchronize();return float(cp.cuda.get_elapsed_time(a,z)),v

def run(qh,save=None,measure=True):
 B=len(qh);wall=time.perf_counter();absolute=time.time();Q=cp.empty(qh.shape,'f4');qin,_=evcall(lambda:Q.set(qh));routes=cp.empty((B,256),'i8');cd=cp.empty((B,256),'f4')
 route_ms,_=evcall(lambda:coarse.search_c(B,faiss.cast_integer_to_float_ptr(Q.data.ptr),256,faiss.cast_integer_to_float_ptr(cd.data.ptr),faiss.cast_integer_to_idx_t_ptr(routes.data.ptr)))
 t=time.perf_counter();counts=cp.zeros(4096,'i4');pairs=cp.empty((4096,B),'i4')
 group_ms,_=evcall(lambda:func['group'](((B*256+255)//256,),(256,),(routes,counts,pairs,B)))
 hc=counts.get();route=routes.get();ms=counts;ns=S.astype('i4');qp=cp.empty(4097,'i8');qp[0]=0;cp.cumsum(ms,out=qp[1:]);sp=cp.empty_like(qp);sp[0]=0;cp.cumsum(ms.astype('i8')*ns,out=sp[1:]);hsp=sp.get()
 qg=cp.empty((int(qp[-1].get()),200),'f4');pack_ms,_=evcall(lambda:check(cl.pack_launch(ptr(Q),ptr(qg),ptr(counts),ptr(pairs),ptr(ms),ptr(qp),B,stream.ptr)))
 pd=cp.arange(B*256+1,dtype='i8');qo=pd[::256]*10;chunks=3;vals=cp.empty(B*256*10,'f4');out=cp.empty(B*256*10,'i8');cv=cp.empty((B,chunks,10),'f4');ci=cp.empty((B,chunks,10),'i8');fv=cp.empty((B,10),'f4');fi=cp.empty((B,10),'i8');mo=cp.arange(B+1,dtype='i8')*(chunks*10)
 ht=np.r_[0,np.cumsum(((hc+63)//64).astype('i8')*((sizes+127)//128))];hs=np.r_[0,np.cumsum((hc+3)//4)].astype('i8')
 capacity=max(int(hsp[hi]-hsp[lo]) for lo,hi in zip(bounds[:-1],bounds[1:]));scores=cp.empty(max(1,capacity),'f4');plans=[]
 for lo,hi in zip(bounds[:-1],bounds[1:]):
  ls=np.flatnonzero(hc[lo:hi])+lo;ng=int(ht[hi]-ht[lo]);nk=int(hs[hi]-hs[lo]);rel=np.zeros(4096,'i8');pos=0;dest=[]
  for l in ls:rel[l]=pos;dest.append((int(l),pos));pos+=int(sizes[l])
  assert pos<=CAP
  tg=cp.asarray(np.clip(ht-ht[lo],0,ng));tk=cp.asarray(np.clip(hs-hs[lo],0,nk));sg=cp.asarray(hsp-hsp[lo]);og=cp.asarray(rel);ig=cp.empty(pos,'i8')
  plans.append((lo,hi,dest,pos,tg,tk,sg,og,ig,ng,nk))
 stream.synchronize();prepare_ms=(time.perf_counter()-t)*1000
 groups=[];totalpack=0.;all_h2d=0.;seen=np.zeros(PAGE,bool) if save is not None else None
 for j,(lo,hi,dest,pos,tg,tk,sg,og,ig,ng,nk) in enumerate(plans):
  if not ng:continue
  t=time.perf_counter();hid=np.empty(pos,'i8')
  for l,p in dest:
   n=int(sizes[l]);o=int(offsets[l]);hstage[p:p+n]=host[o:o+n];hid[p:p+n]=ids[o:o+n]
  cpu_pack=(time.perf_counter()-t)*1000;totalpack+=cpu_pack;X=raw[j%2]
  ht0=time.perf_counter();copy_ms,_=evcall(lambda:X[:pos].set(hstage[:pos]));id_ms,_=evcall(lambda:ig.set(hid));copy_wall=(time.perf_counter()-ht0)*1000;all_h2d+=copy_ms+id_ms
  # Events begin only after the data-ready transfer events have completed.
  a=A(*[ptr(z) for z in [X,qg,scores,vals,out,S,og,ig,tg,pd,qp,sg,counts,pairs,ms,ns]],B)
  gemm,_=evcall(lambda:check(cl.launch(1,0,ng,C.byref(a),stream.ptr)));a.tasks=ptr(tk)
  topk,_=evcall(lambda:check(official.direct_select(3,0,nk,C.byref(a),stream.ptr)))
  groups.append(dict(lo=lo,hi=hi,vectors=pos,raw_bytes=pos*800,cpu_pack_ms=cpu_pack,h2d_ms=copy_ms,id_h2d_ms=id_ms,h2d_wall_ms=copy_wall,gemm_ms=gemm,topk_ms=topk))
 merge_ms,_=evcall(lambda:(func['merge']((B,chunks),(256,),(vals,out,qo,cv,ci,chunks,1024)),func['merge']((B,1),(256,),(cv,ci,mo,fv,fi,1,chunks*10))))
 ans=cp.asnumpy(fi);wall_ms=(time.perf_counter()-wall)*1000;end=time.time();free,total=cp.cuda.runtime.memGetInfo();assert total-free<32*1024**3
 # Offline trace extraction is outside all measured intervals.
 if save is not None:
  np.save(P/f'traces/routes_{save}.npy',route)
  for j,g in enumerate(groups):
   mask=np.zeros(PAGE,bool)
   for l in np.flatnonzero(hc[g['lo']:g['hi']])+g['lo']:
    a=int(offsets[l])*800//4096;z=(int(offsets[l]+sizes[l])*800+4095)//4096;mask[a:z]=True
   pages=np.flatnonzero(mask&~seen).astype('u4');seen|=mask;pages.tofile(P/f'traces/pages_{save}_g{j}.bin');g['pages']=len(pages)
  np.save(P/f'answers/{save}.npy',ans)
 work=int(np.sum(sizes[route]))*400;gemm=sum(g['gemm_ms'] for g in groups);topk=sum(g['topk_ms'] for g in groups)
 return ans,dict(B=B,wall_ms=wall_ms,service_without_feed_ms=wall_ms-totalpack-sum(g['h2d_wall_ms'] for g in groups),absolute_start=absolute,absolute_end=end,gpu_compute_ms=route_ms+group_ms+pack_ms+gemm+topk+merge_ms,route_ms=route_ms,group_ms=group_ms,query_pack_ms=pack_ms,prepare_wall_ms=prepare_ms,gemm_ms=gemm,topk_ms=topk,merge_ms=merge_ms,query_h2d_ms=qin,raw_and_id_h2d_ms=all_h2d,cpu_raw_pack_ms=totalpack,groups=groups,useful_flops=work,raw_bytes=sum(g['raw_bytes'] for g in groups),cold_pages=None if seen is None else int(seen.sum()),max_device_bytes=total-free)

if __name__=='__main__':
 rows=[];ref=None
 try:
  for rep in range(3):
   for B in ([2048,64,128,256,512,1024,4096] if rep%2==0 else [4096,1024,512,256,128,64,2048]):
    gc.collect();cp.get_default_memory_pool().free_all_blocks();run(queries[:B])
    aa=[]
    for start in range(0,4096,B):
     ans,r=run(queries[start:start+B],save=f'B{B}_{start}' if rep==0 else None);r.update(rep=rep,start=start,recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(ans,gt[start:start+B])])));aa.append(ans)
     if ref is not None:assert all(set(a)==set(b) for a,b in zip(ans,ref[start:start+B])),(rep,B,start)
     rows.append(r);(P/'gpu_rows.json').write_text(json.dumps(rows))
    if ref is None:ref=np.concatenate(aa);np.save(P/'reference_answers.npy',ref)
    print('DONE',rep,B,float(np.mean([x['gpu_compute_ms'] for x in rows if x['rep']==rep and x['B']==B])),flush=True)
 finally:
  stop.set();thread.join();(P/'gpu_monitor.json').write_text(json.dumps(monitor))
 target=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()[int(os.environ['CUDA_VISIBLE_DEVICES'])].strip()
 foreign=[x for x in monitor if any(l.split(',')[0].strip()==target and l.split(',')[1].strip()!=str(os.getpid()) for l in x['output'].splitlines() if ',' in l)]
 (P/'audit.json').write_text(json.dumps(dict(pid=os.getpid(),target_uuid=target,foreign=foreign,passed=not foreign)));assert not foreign,'Timing contaminated; retain data but repeat affected intervals'
 for f,h in hashes.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
 (P/'complete.json').write_text(json.dumps(dict(complete=True,rows=len(rows),kernel_sha256=hashes,raw_budget=8*1024**3,raw_allocated=sum(x.nbytes for x in raw),gpu_total_budget=32*1024**3,bounds=bounds,scope='Original GEMM cfg1/carveout50 and cuVS mode3/chunk0; only capacity-bounded CPU-fed list scheduling added. Compute events after data-ready; CPU packing and H2D excluded from gpu_compute_ms but included wall_ms. Prefix/allocation/metadata CPU setup reported separately.'),indent=2));print('BENCHMARK COMPLETE',flush=True)
