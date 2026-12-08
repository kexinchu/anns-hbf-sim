"""Finite real CUTLASS query-tile tuning and exact three-slot transfer pipeline.
GPU0 smoke only; coordinated GPU1 formal runs. Frozen prior artifacts read-only.
"""
import os,sys,json,time,hashlib,ctypes as C,argparse,socket,functools,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PARENT=ROOT.parent
for key,sub in [('CUPY_CACHE_DIR','cupy-cache'),('CUDA_CACHE_PATH','cuda-cache'),('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg-cache')]:
 os.environ.setdefault(key,str(PARENT/sub));Path(os.environ[key]).mkdir(parents=True,exist_ok=True)
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import numpy as np,cupy as cp
assert socket.gethostname().split('.')[0]=='cloudsys02'
DATA=Path('/dev/shm/kec23008-anns-distance-shapes-20261119/bigann-data')
X=np.load(DATA/'vectors.npy',mmap_mode='r');Q=np.load(DATA/'queries.npy',mmap_mode='r');IDS=np.load(DATA/'ids.npy',mmap_mode='r');REF=np.load(DATA/'reference_keys.npy')
R=20000;D=128;CAP=32*1024**3
assert X.shape==(1024,R,D) and Q.shape==(1024,D) and IDS.dtype==np.uint32
cp.get_default_memory_pool().set_limit(size=CAP)
V=C.c_void_p;I=C.c_int
class Args(C.Structure):_fields_=[(x,V) for x in ['x','q','nx','nq','ids','keys','part']]+[(x,I) for x in ['R','B','M']]
LIB=C.CDLL(str(ROOT/'libsmalln.so'));LIB.launch_smalln.argtypes=[I,I,C.POINTER(Args),V];LIB.launch_smalln.restype=I
RT=C.CDLL('/home/kec23008/miniconda3/envs/gpu-anns/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12')
RECORD=RT.cudaEventRecordWithFlags;RECORD.argtypes=[V,V,C.c_uint];RECORD.restype=I
# cfg, half, actual threadblock query/candidate axes, warp axes, K tile.
CFGS={0:(True,16,64,16,32,64),1:(True,16,128,16,32,64),2:(True,16,256,16,64,64),3:(False,4,128,4,128,8),4:(False,8,128,8,64,8),5:(False,16,128,8,64,8)}
MOD=cp.RawModule(code=(ROOT/'reference_kernels.cu').read_text()+'\n'+(ROOT/'convert.cu').read_text(),options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
FN={n:MOD.get_function(n) for n in ['fuseddp64','fuseddp128','fuseddp256','warp_dp','select256','merge1024','convert_small_f16','convert_small_f32']}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def in_stream(st,call,*args,**kwargs):
 prev=cp.cuda.get_current_stream();st.use()
 try:return call(*args,**kwargs)
 finally:prev.use()
def pinned(shape,dtype):
 size=int(np.prod(shape));mem=cp.cuda.alloc_pinned_memory(size*np.dtype(dtype).itemsize)
 return mem,np.frombuffer(mem,dtype,count=size).reshape(shape)
def name(v):return f'dp{v[1]}' if v[0]=='dp' else f'cut{v[1]}_m{v[2]}_f{v[3]}'
def manifest(v):
 if v[0]=='dp':return dict(name=name(v),family='exact unsigned DP4A',tile_candidates=v[1] or 256,fused_local_top10=v[1]!=0,actual_queries=1)
 h,m,n,wm,wn,k=CFGS[v[1]]
 return dict(name=name(v),family='CUTLASS FP16xFP16 FP32acc' if h else 'CUTLASS FP32 SIMT',fused=bool(v[3]),actual_queries=1,api_query_rows=v[2],threadblock_query_rows=m,threadblock_candidates=n,warp_query_rows=wm,warp_candidates=wn,Ktile=k,layout='Q[Mpad,128] RowMajor times X[128,R] ColumnMajor; only query row0 eligible',useful_pairs=R,geometric_pairs=m*((R+n-1)//n)*n)
class Slot:
 def __init__(self,B):
  self.B=B;self.pins=[];self.host={};self.dev={};self.pending=None
  for k,shape,dt in [('x',(B,R,D),np.uint8),('q',(B,D),np.uint8),('ids',(B,R),np.uint32),('out',(B,10),np.uint64)]:
   p,a=pinned(shape,dt);self.pins.append(p);self.host[k]=a;self.dev[k]=cp.empty(shape,dt)
  for k,shape,dt in [('converted',(B,R,D),cp.float32),('qconverted',(B,16,D),cp.float32),('nx',(B,R),cp.uint32),('nq',(B,),cp.uint32),('keys',(B,R),cp.uint64),('part',(B,((R+63)//64)*10),cp.uint64),('middle',(B,40),cp.uint64)]:self.dev[k]=cp.empty(shape,dt)
  self.xhalf=self.dev['converted'].view(cp.float16).reshape(-1)[:B*R*D].reshape(B,R,D)
  self.qhalf=self.dev['qconverted'].view(cp.float16).reshape(-1)[:B*16*D].reshape(B,16,D)
  self.ready=cp.cuda.Event(disable_timing=True);self.computed=cp.cuda.Event(disable_timing=True);self.returned=cp.cuda.Event(disable_timing=True)
  self.graphs={}
class Engine:
 def __init__(self,B):
  self.B=B;self.h2d=cp.cuda.Stream(non_blocking=True);self.compute=cp.cuda.Stream(non_blocking=True);self.d2h=cp.cuda.Stream(non_blocking=True)
  self.slots=[Slot(B) for _ in range(3)];self.eviction=cp.zeros(8*1024**2,cp.uint32);cp.cuda.runtime.deviceSynchronize()
  self.graph_setup=[];self.ready_supply=None
 def prepare_ready_supply(self,lo,count):
  begin=time.perf_counter_ns();pins=[];host={}
  for k,src in [('x',X),('q',Q),('ids',IDS)]:
   p,a=pinned((count,)+src.shape[1:],src.dtype);pins.append(p);np.copyto(a,src[lo:lo+count]);host[k]=a
  self.ready_supply=(lo,count,pins,host)
  return dict(query_start=lo,query_count=count,pinned_payload_bytes=sum(a.nbytes for a in host.values()),initial_pin_and_copy_ms=(time.perf_counter_ns()-begin)/1e6,scope='Pinned-ready supply control only; initial preparation outside control endpoint; identical extra pinned allocation for serial and async')
 def ledger(self):
  free,total=cp.cuda.runtime.memGetInfo();sampled=total-free
  assert sampled<CAP,(sampled,CAP)
  return dict(slots=3,per_slot_device_arrays={k:int(v.nbytes) for k,v in self.slots[0].dev.items()},per_slot_pinned_payload=sum(v.nbytes for v in self.slots[0].host.values()),device_explicit_bytes=sum(sum(v.nbytes for v in s.dev.values()) for s in self.slots)+self.eviction.nbytes,pinned_payload_bytes=sum(sum(v.nbytes for v in s.host.values()) for s in self.slots),common_device_ceiling_bytes=CAP,pool_live_bytes=cp.get_default_memory_pool().used_bytes(),sampled_device_used_bytes=sampled,limit_scope='Sampled device usage plus explicit arrays, not a hardware-certified transient peak. Exact same allocated slots and buffers for all variants/schedules; converted half aliases prefix of FP32 scratch.')
 def sync(self):self.h2d.synchronize();self.compute.synchronize();self.d2h.synchronize()
 def stage_sync(self,s,lo):
  for k,src in [('x',X),('q',Q),('ids',IDS)]:np.copyto(s.host[k],src[lo:lo+self.B]);s.dev[k].set(s.host[k],stream=self.h2d)
  self.h2d.synchronize()
 def work(self,s,v):
  d=s.dev;st=self.compute
  def launch():
   if v[0]=='dp':
    tile=v[1]
    if tile:
     FN['fuseddp'+str(tile)](((R+tile-1)//tile,self.B),(128,),(d['x'],d['q'],d['ids'],d['part'],R),stream=st)
    else:
     tile=256;FN['warp_dp'](((R+7)//8,self.B),(256,),(d['x'],d['q'],d['ids'],d['keys'],R),stream=st)
     FN['select256'](((R+255)//256,self.B),(128,),(d['keys'],d['part'],R),stream=st)
   else:
    cfg,M,fused=v[1:];half,_,tile,_,_,_=CFGS[cfg];xx=s.xhalf if half else d['converted'];qq=s.qhalf if half else d['qconverted']
    FN['convert_small_f16' if half else 'convert_small_f32'](((R+7)//8,self.B),(256,),(d['x'],d['q'],xx,qq,d['nx'],d['nq'],R),stream=st)
    args=Args(xx.data.ptr,qq.data.ptr,d['nx'].data.ptr,d['nq'].data.ptr,d['ids'].data.ptr,d['keys'].data.ptr,d['part'].data.ptr,R,self.B,M)
    status=LIB.launch_smalln(cfg,fused,C.byref(args),V(st.ptr))
    if status:raise RuntimeError(('smalln',v,status))
    if not fused:
     tile=256;FN['select256'](((R+255)//256,self.B),(128,),(d['keys'],d['part'],R),stream=st)
   n=((R+tile-1)//tile)*10;inp=d['part']
   if n>1024:FN['merge1024'](((n+1023)//1024,self.B),(256,),(inp,d['middle'],n),stream=st);n=((n+1023)//1024)*10;inp=d['middle']
   FN['merge1024']((1,self.B),(256,),(inp,d['out'],n),stream=st)
  return in_stream(st,launch)
 def graph(self,s,v,timed=False):
  key=tuple(v)+(('timed',) if timed else ())
  if key not in s.graphs:
   self.sync();t=time.perf_counter_ns();self.work(s,v);self.compute.synchronize();start=cp.cuda.Event();end=cp.cuda.Event();self.compute.begin_capture()
   try:
    if timed:assert RECORD(V(start.ptr),V(self.compute.ptr),1)==0
    self.work(s,v)
    if timed:assert RECORD(V(end.ptr),V(self.compute.ptr),1)==0
    g=self.compute.end_capture()
   except BaseException:
    try:self.compute.end_capture()
    except BaseException:pass
    raise
   s.graphs[key]=(g,start,end) if timed else g;self.graph_setup.append(dict(variant=name(v),timed=timed,wall_ns=time.perf_counter_ns()-t))
  return s.graphs[key]
 def validate(self,v,lo=0,all_keys=False):
  s=self.slots[0];self.stage_sync(s,lo);self.work(s,v);self.compute.synchronize();ans=cp.asnumpy(s.dev['out'],stream=self.compute)
  assert np.array_equal(ans,REF[lo:lo+self.B]),(v,lo,'top10')
  if all_keys and v[0]=='cut' and not v[3]:
   keys=cp.asnumpy(s.dev['keys'],stream=self.compute)
   for r in range(self.B):
    dis=((X[lo+r].astype(np.int64)-Q[lo+r].astype(np.int64))**2).sum(1);ref=(dis.astype(np.uint64)<<np.uint64(32))|IDS[lo+r].astype(np.uint64)
    assert np.array_equal(keys[r],ref),(v,lo,r,'allkeys')
  return ans
 def resident(self,v,lo,count):
  self.sync();s=self.slots[0];self.stage_sync(s,lo);g,a,b=self.graph(s,v,True);times=[];ans=[]
  # External event nodes are inside the graph: no Python dispatch gaps.
  for q in range(lo,lo+count,self.B):
   self.stage_sync(s,q);in_stream(self.compute,lambda:cp.add(self.eviction,np.uint32(1),out=self.eviction));g.launch(self.compute);b.synchronize()
   times.append(cp.cuda.get_elapsed_time(a,b));got=cp.asnumpy(s.dev['out'],stream=self.compute);assert np.array_equal(got,REF[q:q+self.B]);ans.append(got)
  return times,np.concatenate(ans)
 def stream(self,v,mode,lo,count,use_graph=True,activity=None,diagnostic=False,pinned_ready=False):
  assert mode in ('serial','async');self.sync()
  if use_graph:
   for s in self.slots:
    if tuple(v) not in s.graphs:self.stage_sync(s,0);self.graph(s,v)
  self.sync();answers=np.empty((count,10),np.uint64);logs=[];completed=0
  def mark(label,**kw):
   if activity:activity.mark(label+' '+json.dumps(kw,separators=(',',':')))
  def drain(s):
   nonlocal completed
   if s.pending is None:return
   q,slotid,entry=s.pending;s.returned.synchronize();np.copyto(answers[q-lo:q-lo+self.B],s.host['out']);completed+=self.B
   if diagnostic:entry['cpu_answer_ready_ns']=time.perf_counter_ns()
   s.pending=None
  if activity:activity.mark('endpoint_start')
  begin=time.perf_counter_ns();mark('stream_begin',variant=name(v),mode=mode,lo=lo,count=count)
  for idx,q in enumerate(range(lo,lo+count,self.B)):
   sid=idx%3;s=self.slots[sid];drain(s);entry=dict(slot=sid,query_start=q,query_count=self.B)
   if diagnostic:entry['host_staging_begin_ns']=time.perf_counter_ns()
   mark('host_staging_begin',slot=sid,lo=q)
   if pinned_ready:
    base,total,_,host=self.ready_supply;assert base<=q and q+self.B<=base+total
    payload={k:host[k][q-base:q-base+self.B] for k in ('x','q','ids')}
   else:
    for k,src in [('x',X),('q',Q),('ids',IDS)]:np.copyto(s.host[k],src[q:q+self.B])
    payload=s.host
   mark('host_staging_end',slot=sid,lo=q)
   if diagnostic:entry['host_staging_end_ns']=time.perf_counter_ns()
   for k in ('x','q','ids'):s.dev[k].set(payload[k],stream=self.h2d)
   s.ready.record(self.h2d);self.compute.wait_event(s.ready)
   if use_graph:s.graphs[tuple(v)].launch(self.compute)
   else:self.work(s,v)
   s.computed.record(self.compute);self.d2h.wait_event(s.computed)
   cp.cuda.runtime.memcpyAsync(s.host['out'].ctypes.data,s.dev['out'].data.ptr,s.dev['out'].nbytes,cp.cuda.runtime.memcpyDeviceToHost,self.d2h.ptr)
   s.returned.record(self.d2h);s.pending=(q,sid,entry);logs.append(entry)
   if diagnostic:entry['host_submitted_ns']=time.perf_counter_ns()
   if mode=='serial':drain(s)
  for s in self.slots:drain(s)
  end=time.perf_counter_ns();mark('stream_end',completed=completed)
  if activity:activity.mark('endpoint_end')
  assert completed==count and np.array_equal(answers,REF[lo:lo+count]),(v,mode,'full stream reference')
  return dict(wall_ms=(end-begin)/1e6,query_count=count,batch=self.B,variant=name(v),mode=mode,use_graph=use_graph,pinned_ready=pinned_ready,includes='H2D, conversion if needed, complete distance+top10, D2H, ring waits, final drain and answer copy; host staging also included unless pinned_ready=true',cache='No artificial cache touch in stream endpoint; actual newly supplied payload defines cache state',batch_log=logs,ordinary_timing_instrumentation=diagnostic),answers
 def close(self):self.sync();self.slots.clear();self.ready_supply=None;del self.eviction;gc.collect();cp.get_default_memory_pool().free_all_blocks()

def all_variants():
 vs=[('dp',k) for k in (0,64,128,256)]
 for cfg in CFGS:
  for m in (1,2,4,8,16):
   if m<=CFGS[cfg][1]:
    for fused in (0,1):vs.append(('cut',cfg,m,fused))
 return vs

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--run',action='store_true');ap.add_argument('--profile',action='store_true');ap.add_argument('--batches',default='1,8,32,128');ap.add_argument('--profile-choice',default='matrix_fused');ap.add_argument('--choices');ap.add_argument('--activity-out');a=ap.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);assert str(out).startswith(str(PARENT))
 assert sum([a.smoke,a.run,a.profile])==1
 if not a.smoke:assert os.environ['CUDA_VISIBLE_DEVICES']=='1','Formal paired runs on GPU1 only'
 files=[ROOT/n for n in ['bench.py','smalln.cu','libsmalln.so','reference_kernels.cu','convert.cu']];hashes={p.name:sha(p) for p in files}
 result=dict(complete=False,sources=hashes,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],candidate_manifest=[manifest(v) for v in all_variants()],rows=[],tuning=[],choices={},answers=[],ledger=[],scope='Frozen real candidate consumption and host-payload stream only, no NVMe/candidate generation/arrival SLO. Historical confirmation cohort reused; not pristine new scientific holdout.')
 def save():(out/'results.json').write_text(json.dumps(result,indent=2))
 def save_answer(arr,file_stem,**kw):
  f=out/(file_stem+'.npy');np.save(f,arr);result['answers'].append(dict(file=f.name,sha256=sha(f),**kw))
 try:
  for B in map(int,a.batches.split(',')):
   if a.smoke and B!=1:continue
   e=Engine(B);result['ledger'].append(dict(batch=B,**e.ledger()));supported=[]
   if a.smoke:
    for v in all_variants():
     e.validate(v,0,True);e.validate(v,129,True);supported.append(name(v));print('SMOKE',name(v),flush=True)
    # Genuine wraparound pipeline correctness, both schedules and submission modes.
    for v in [('dp',0),('dp',256),('cut',0,1,1),('cut',3,1,0)]:
     e.resident(v,128,16)
     for mode in ('serial','async'):
      for graph in (False,True):
       row,ans=e.stream(v,mode,128,16,graph,diagnostic=True);result['rows'].append(row);save_answer(ans,f'smoke_{name(v)}_{mode}_{graph}',query_start=128,count=16)
    result['supported']=supported;save();e.close();continue
   if a.profile:
    prior=json.loads(Path(a.choices).read_text());chosen=prior['choices'][str(B)];v=tuple(chosen[a.profile_choice]);e.validate(v,128,False);e.stream(v,'async',0,128,True)
    sys.path.insert(0,str(PARENT/'activity'));from activity import Activity
    act=Activity(a.activity_out);act.start()
    try:
     row,ans=e.stream(v,'async',128,128,True,act,True);e.sync()
    finally:e.sync();act.stop()
    result['rows'].append(row);save_answer(ans,f'profile_b{B}_{name(v)}',query_start=128,count=128);save();e.close();continue
   # Every finite supported candidate is screened only on first128 rows.
   measurements={}
   for v in all_variants():
    e.validate(v,0,False);ts=[]
    for calibration_repeat in range(3):
     values,ans=e.resident(v,0,128);ts.extend(values)
    measurements[name(v)]=float(np.mean(ts));result['tuning'].append(dict(batch=B,variant=list(v),mean_ms=measurements[name(v)],batch_graph_span_ms=ts,query_start=0,count=128,repeats=3));print('TUNE',B,name(v),measurements[name(v)],flush=True)
   families=dict(dp=[v for v in all_variants() if v[0]=='dp'],matrix_unfused=[v for v in all_variants() if v[0]=='cut' and v[3]==0],matrix_fused=[v for v in all_variants() if v[0]=='cut' and v[3]==1])
   chosen={label:min(vs,key=lambda v:measurements[name(v)]) for label,vs in families.items()}
   f=chosen['matrix_fused'];chosen['same_mainloop_unfused']=('cut',f[1],f[2],0)
   result['choices'][str(B)]={k:list(v) for k,v in chosen.items()};save();print('CHOSEN',B,chosen,flush=True)
   arms=list(chosen.items())
   for rep in range(3):
    # Matched current-device resident consumption and complete finite streams.
    for label,v in arms[rep%len(arms):]+arms[:rep%len(arms)]:
     ts,ans=e.resident(v,128,896);result['rows'].append(dict(scope='resident_confirmation',batch=B,label=label,variant=list(v),repeat=rep,batch_graph_span_ms=ts,query_start=128,query_count=896,cache='32MiB same-stream add before graph, outside graph'))
     save_answer(ans,f'resident_b{B}_{label}_r{rep}',batch=B,label=label,repeat=rep,query_start=128,count=896)
    cases=[(label,v,mode) for label,v in arms for mode in ('serial','async')]
    for label,v,mode in cases[rep%len(cases):]+cases[:rep%len(cases)]:
     row,ans=e.stream(v,mode,128,896,True);row.update(scope='host_payload_finite_stream',label=label,repeat=rep);result['rows'].append(row)
     save_answer(ans,f'stream_b{B}_{label}_{mode}_r{rep}',batch=B,label=label,mode=mode,repeat=rep,query_start=128,count=896);save();print('CONFIRM',B,label,mode,rep,row['wall_ms'],flush=True)
   if B==128:
    result['pinned_ready_preparation']=e.prepare_ready_supply(128,896)
    matrix_label=min(('matrix_fused','matrix_unfused'),key=lambda label:measurements[name(chosen[label])])
    controls=[('dp',chosen['dp']),('matrix',chosen[matrix_label])]
    for rep in range(3):
     cases=[(label,v,mode) for label,v in controls for mode in ('serial','async')]
     for label,v,mode in cases[rep%4:]+cases[:rep%4]:
      row,ans=e.stream(v,mode,128,896,True,pinned_ready=True);row.update(scope='pinned_ready_finite_stream',label=label,repeat=rep);result['rows'].append(row)
      save_answer(ans,f'ready_b{B}_{label}_{mode}_r{rep}',batch=B,label=label,mode=mode,repeat=rep,query_start=128,count=896);save()
   result['ledger'][-1]['after']=e.ledger();result['ledger'][-1]['graph_preparation']=e.graph_setup;e.close();save()
  assert hashes=={p.name:sha(p) for p in files},'source changed during run';result['complete']=True;save();print('COMPLETE',flush=True)
 except BaseException as exc:result['failure']=repr(exc);save();raise
if __name__=='__main__':main()
