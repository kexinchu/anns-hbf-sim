"""Same FP32 T2I trace, finite real CUTLASS small-query family and resident pipeline.
Query dimension is M. No storage, HBF or arrival batching is simulated.
"""
from pathlib import Path
exec(Path(__file__).with_name('context.py').read_text())
PROFILE_CAPTURE=None
CONTROL_PREP_ALL=False
exec((ROOT/'baseline.py').read_text())
# Strong cuBLAS selector: four independent query warps per CTA.
k=(ROOT/'kernels.cu').read_text();block=k[k.index('extern "C" __global__ void select_scores'):k.index('// True SIMT')]
selector_modules=[]
for sb in (512,1024):
 code=block.replace('select_scores',f'mw{sb}').replace('128',str(sb)).replace('v[4]',f'v[{sb//32}]').replace('ix[4]',f'ix[{sb//32}]').replace('j<4',f'j<{sb//32}').replace('rr=blockIdx.y,','rr=blockIdx.y*4+threadIdx.x/32,').replace('if(w==0)for','for')
 m=cp.RawModule(code='#define INFINITY (1.0f/0.0f)\n'+code,options=('--std=c++17',));selector_modules.append(m);func[f'mw{sb}']=m.get_function(f'mw{sb}')
 src=(ROOT/'baseline.py').read_text().replace('def baseline(',f'def baseline_mw{sb}(').replace('tile=1024 if',f'tile={sb} if').replace("func['select_scores1024' if wide else 'select_scores']",f"func['mw{sb}']").replace('(g,m,(n+tile-1)//tile),(256 if wide else 32,)','(g,(m+3)//4,(n+tile-1)//tile),(128,)')
 exec(src)
class A(C.Structure):
 _fields_=[(n,C.c_void_p) for n in ['x','q','scores','vals','out','sizes','off','ids','tasks','pd','qp','sp','count','pairs','ms','ns']]+[('B',C.c_int)]
configs=[(8,128,8,64),(16,128,8,64),(32,128,16,64),(64,128,32,64),(32,256,16,64),(64,256,32,64)]
libs=[]
for name in ['libcutlass_smalln.so','libcutlass_smalln_resources.so']:
 z=C.CDLL(str(ROOT/name));z.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.select_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p];libs.append(z)
def ptr(x):return None if x is None else x.data.ptr
def check(status):
 if status:raise RuntimeError(('CUDA launch',status))
class Plan:pass
workers=[cp.cuda.Stream(non_blocking=True),cp.cuda.Stream(non_blocking=True)]
def route(qh):
 # FAISS owns a default-stream resource. Route exactly once on the default
 # stream; explicitly publish its result before worker stream use.
 with cp.cuda.Stream.null:
  dq=cp.asarray(qh);rt=cp.empty((len(qh),256),cp.int64);cd=cp.empty_like(rt,dtype=cp.float32)
  coarse.search_c(len(qh),faiss.cast_integer_to_float_ptr(dq.data.ptr),256,faiss.cast_integer_to_float_ptr(cd.data.ptr),faiss.cast_integer_to_idx_t_ptr(rt.data.ptr));ready=cp.cuda.Event();ready.record()
 return dq,rt,cd,ready

def prepare(dq,routes,ready,spec,stream,list_partition=None,copy_result=True):
 cfg,fuse,sb,resource=spec;bm,bn,wm,wn=configs[cfg];sb=bn if fuse else sb;B=len(dq);cl=libs[resource];p=Plan();p.stream=stream;p.cl=cl;p.spec=spec
 with stream:
  stream.wait_event(ready)
  counts=cp.zeros(4096,cp.int32);pairs=cp.empty((4096,B),cp.int32);func['group'](((B*256+255)//256,),(256,),(routes,counts,pairs,B))
  mask=None
  if list_partition is not None:
   ix,npieces=list_partition;mask=cp.arange(4096,dtype=cp.int32)%npieces==ix;counts=counts*mask
  ms=counts;ns=S.astype(cp.int32);qp=cp.empty(4097,cp.int64);qp[0]=0;cp.cumsum(ms,out=qp[1:]);sp=cp.empty_like(qp);sp[0]=0;cp.cumsum(ms.astype(cp.int64)*ns,out=sp[1:])
  qg=cp.empty((int(qp[-1].get(stream=stream)),200),cp.float32);scorecount=int(sp[-1].get(stream=stream));scores=None if fuse else cp.empty(scorecount,cp.float32)
  check(cl.pack_launch(ptr(dq),ptr(qg),ptr(counts),ptr(pairs),ptr(ms),ptr(qp),B,stream.ptr))
  tiles=(S+sb-1)//sb
  if mask is not None:tiles=tiles*mask
  pd=cp.empty(B*256+1,cp.int64);pd[0]=0;cp.cumsum(tiles[routes.ravel()],out=pd[1:]);qo=pd[::256]*10;total=int(pd[-1].get(stream=stream));chunks=(int(cp.max(cp.diff(qo)).get(stream=stream))+1023)//1024
  vals=cp.empty(total*10,cp.float32);out=cp.empty(total*10,cp.int64);cv=cp.empty((B,chunks,10),cp.float32);ci=cp.empty((B,chunks,10),cp.int64);fv=cp.empty((B,10),cp.float32);fi=cp.empty((B,10),cp.int64);mo=cp.arange(B+1,dtype=cp.int64)*(chunks*10)
  tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(((ms+bm-1)//bm).astype(cp.int64)*((ns+bn-1)//bn),out=tasks[1:]);nt=int(tasks[-1].get(stream=stream))
  stasks=cp.empty_like(tasks);stasks[0]=0;cp.cumsum(((counts+3)//4)*tiles,out=stasks[1:]);snt=int(stasks[-1].get(stream=stream))
  a=A(*[ptr(z) for z in [X,qg,scores,vals,out,S,O,ID,tasks,pd,qp,sp,counts,pairs,ms,ns]],B)
  pinned=cp.cuda.alloc_pinned_memory(B*10*8);hostans=np.frombuffer(pinned,dtype=np.int64,count=B*10).reshape(B,10)
 p.keep=[mask,dq,routes,ready,counts,pairs,ms,ns,qp,sp,qg,scores,tiles,pd,qo,vals,out,cv,ci,fv,fi,mo,tasks,stasks,pinned]
 p.meta=dict(query_count=B,spec=spec,shape=configs[cfg],selector_tile=sb,query_axis='M',K=200,K_tile=8,useful_pairs=scorecount,logical_tile_count=nt,tile_capacity_pairs=nt*bm*bn,score_bytes=0 if fuse else int(scores.nbytes),partial_top10_bytes=int(vals.nbytes+out.nbytes))
 import weakref
 owner=weakref.proxy(p)
 p.events=[]
 def stamp(label):
  e=cp.cuda.Event();e.record(stream);owner.events.append((label,e))
 def submit():
  with stream:
   stamp('core_start');a.tasks=ptr(tasks);check(cl.launch(cfg,int(fuse),nt,C.byref(a),stream.ptr));stamp('matrix_or_fused_local')
   if not fuse:a.tasks=ptr(stasks);check(cl.select_launch(sb,snt,C.byref(a),stream.ptr));stamp('local_top10')
   func['merge']((B,chunks),(256,),(vals,out,qo,cv,ci,chunks,1024));func['merge']((B,1),(256,),(cv,ci,mo,fv,fi,1,chunks*10));stamp('global_merge')
   if copy_result:fi.get(stream=stream,out=hostans,blocking=False);stamp('result_copy')
   owner.done=owner.events[-1][1]
 p.submit=submit;p.hostans=hostans;p.fi=fi;p.fv=fv;return p

def cut_endpoint(qh,spec,parts=1,nstreams=1,policy='query'):
 assert nstreams in (1,2) and parts in (1,2,4) and len(qh)%parts==0
 wall=time.perf_counter_ns()
 if PROFILE_CAPTURE is not None:PROFILE_CAPTURE.mark('endpoint_start')
 dq,rt,cd,ready=route(qh);plans=[];chunk=len(qh)//parts
 for i in range(parts):
  if policy=='query':p=prepare(dq[i*chunk:(i+1)*chunk],rt[i*chunk:(i+1)*chunk],ready,spec,workers[i%nstreams])
  else:p=prepare(dq,rt,ready,spec,workers[i%nstreams],(i,parts),False)
  plans.append(p)
  if not CONTROL_PREP_ALL:p.submit()
 if CONTROL_PREP_ALL:
  for p in plans:p.submit()
 if policy=='query':
  for p in plans:p.done.synchronize()
  ans=np.concatenate([p.hostans for p in plans])
 else:
  # Keep all original query/list groups intact. Each list belongs to exactly
  # one partition. Merge each query's per-part top10 on GPU after done events.
  with cp.cuda.Stream.null:
   for p in plans:cp.cuda.Stream.null.wait_event(p.done)
   iv=cp.stack([p.fv for p in plans],axis=1).reshape(len(qh),parts*10);ii=cp.stack([p.fi for p in plans],axis=1).reshape(len(qh),parts*10)
   qo=cp.arange(len(qh)+1,dtype=cp.int64)*(parts*10);fv=cp.empty((len(qh),10),cp.float32);fi=cp.empty((len(qh),10),cp.int64)
   func['merge']((len(qh),1),(256,),(iv,ii,qo,fv,fi,1,parts*10));ans=cp.asnumpy(fi)
 elapsed=(time.perf_counter_ns()-wall)/1e6
 if PROFILE_CAPTURE is not None:PROFILE_CAPTURE.mark('endpoint_end')
 free,cap=cp.cuda.runtime.memGetInfo();live=cp.get_default_memory_pool().used_bytes();assert cap-free<32*1024**3,(cap-free,live)
 hr=cp.asnumpy(rt);stats=[]
 for p in plans:
  p.meta['stage_event_envelopes_ms']={p.events[i][0]:cp.cuda.get_elapsed_time(p.events[i-1][1],p.events[i][1]) for i in range(1,len(p.events))};stats.append(p.meta)
 return ans,hr,dict(wall_ms=elapsed,batch=len(qh),parts=parts,nstreams=nstreams,partition_policy=policy,partitions=stats,score_bytes=sum(p.meta['score_bytes'] for p in plans),useful_pairs=sum(p.meta['useful_pairs'] for p in plans),tile_capacity_pairs=sum(p.meta['tile_capacity_pairs'] for p in plans),pool_live_bytes=live,device_allocated_bytes=cap-free,route_sha256=hashlib.sha256(hr.tobytes()).hexdigest(),scope='CPU query to CPU full top10, resident index. Default-stream coarse route once, ready event, per-part worker stream grouping/packing/compute/select/merge/nonblocking pinned D2H, explicit done drain. All owners retained through drain. No HBF/storage or arrival delay.')

def dispatch(qh,label,spec=None,parts=1,nstreams=1,policy='query'):
 if label.startswith('cut'):return cut_endpoint(qh,spec,parts,nstreams,policy)
 if label=='grouped_fast':return baseline(qh,'grouped_fast_1024')
 if label.startswith('cublas_mw'):return globals()['baseline_mw'+label[9:]](qh,'bucketed_1024')
 return baseline(qh,label)

def same(ans,ref,where):
 ok=np.all(np.sort(ans,axis=1)==np.sort(ref,axis=1),axis=1)
 if not ok.all():
  np.savez(ROOT/('failure_'+str(where).replace('/','_')+'.npz'),actual=ans,reference=ref,bad=np.flatnonzero(~ok));raise AssertionError(('top10 mismatch',where,int((~ok).sum())))
 return True

def save(name,data):
 (ROOT/name).write_text(json.dumps(data,indent=2))
def frozen():return json.loads((ROOT/'frozen.json').read_text())
def snapshot(tag):
 import subprocess
 text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv'],text=True);(ROOT/f'gpu_{args.phase}_{tag}.csv').write_text(text)
 print('GPU_SNAPSHOT',tag,text,flush=True)
 others=[line for line in text.splitlines()[1:] if line.strip() and int(line.split(',')[0])!=os.getpid()]
 if others:raise RuntimeError(('other CUDA process during formal run',others))

