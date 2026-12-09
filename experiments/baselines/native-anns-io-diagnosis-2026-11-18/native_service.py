"""Real GPU candidate generation + O_DIRECT NVMe + GPU exact rerank.
Remote only. Shared CUDA state is protected by a single stage scheduler.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,ctypes as C,hashlib,json,queue,resource,shutil,socket,sys,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent
SRC=Path('/home/kexin/ivf-shared-layout-2026-11-18')
DATA=Path('/data/bigann1b-gate')
sys.path.insert(0,str(SRC))
import numpy as np
import cupy as cp
from adaptive_native_producer import ResidentProducer
from ordinary_serving import OrdinaryServing
import frozen_miq_router
from frozen_miq_router import FrozenMIQ317
from sector_raw_consumer_hierarchical_r50k import LOCAL
from sector_raw_consumer_r50k import TOP10

EXACT=cp.RawKernel(r'''
extern "C" __global__ void compact_exact(const unsigned char*raw,const float*q,int n,unsigned long long*keys){
 int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;const unsigned char*r=raw+(unsigned long long)i*132;
 unsigned id=(unsigned)r[0]|((unsigned)r[1]<<8)|((unsigned)r[2]<<16)|((unsigned)r[3]<<24),d=0;
 for(int j=0;j<128;j++){int x=(int)r[j+4]-(int)q[j];d+=x*x;}
 keys[i]=((unsigned long long)d<<32)|id;
}''','compact_exact')

def ns():return time.monotonic_ns()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)

# ABI field names are finalized with native_io.cpp before execution.
class IoStats(C.Structure):
 _fields_=[(x,C.c_uint64) for x in ['pages','hits','extents','read_bytes','start_ns','done_ns','error','events_written','cache_entries','cache_capacity']]
class IoEvent(C.Structure):
 _fields_=[(x,C.c_uint64) for x in ['enqueue_ns','start_ns','read_begin_ns','read_end_ns','copy_end_ns','disk','first_page','length_pages','requested_pages','worker']]
class IoTelemetry(C.Structure):
 _fields_=[(x,C.c_uint64) for x in ['version','backend','worker_budget','actual_threads','inflight_limit','buffer_bytes','build_wall_ns','build_cpu_ns','submit_wall_ns','submit_cpu_ns','credit_wait_wall_ns','credit_wait_cpu_ns','drain_wait_wall_ns','drain_wait_cpu_ns','caller_cpu_ns','details_written']]
class IoDetail(C.Structure):
 _fields_=[(x,C.c_uint64) for x in ['eligible_ns','admitted_ns','queue_depth_at_admit','read_cpu_ns','read_syscall_wall_ns','read_syscall_calls','copy_cpu_ns','copy_wall_ns','cache_put_cpu_ns','cache_put_wall_ns','submit_cpu_share_ns','reap_cpu_share_ns','completion_observed_ns','submit_batch_size','backend','buffer_slot']]
class IoResources(C.Structure):
 _fields_=[(x,C.c_uint64) for x in ['version','backend','registered_files','registered_buffers','registered_buffer_bytes','ring_mapping_bytes','ring_mapping_page_bytes','sq_entries','cq_entries','setup_wall_ns','register_wall_ns','memlock_soft','memlock_hard','buffer_bytes','kernel_extra_bytes','reserved']]

class NativeIO:
 def __init__(self,workers,cache_mb,backend=0,inflight=16):
  self.lib=C.CDLL(str(ROOT/'native_io.so'))
  self.lib.io_create_ex.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_uint64,C.c_int,C.c_int];self.lib.io_create_ex.restype=C.c_void_p
  self.lib.io_destroy.argtypes=[C.c_void_p]
  self.lib.io_read.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_int,C.c_int,C.POINTER(IoStats),C.POINTER(IoEvent),C.c_size_t]
  self.lib.io_read.restype=C.c_int
  self.lib.io_read_ex.argtypes=self.lib.io_read.argtypes+[C.POINTER(IoTelemetry),C.POINTER(IoDetail),C.c_size_t]
  self.lib.io_read_ex.restype=C.c_int
  self.lib.gather_records.argtypes=[C.c_void_p]*4+[C.c_size_t]
  self.ctx=self.lib.io_create_ex(str(DATA/'imi-runs/cells.bin').encode(),b'/home/kexin/bigann1b-imi-runs/cells.bin',workers,cache_mb*1024**2,backend,inflight)
  assert self.ctx,'native O_DIRECT context failed'
  self.lib.io_get_resources.argtypes=[C.c_void_p,C.POINTER(IoResources)];self.lib.io_get_resources.restype=C.c_int
  rr=IoResources();assert self.lib.io_get_resources(self.ctx,C.byref(rr))==0
  self.resources={n:int(getattr(rr,n)) for n,_ in IoResources._fields_}
  if self.resources['kernel_extra_bytes']==2**64-1:self.resources['kernel_extra_bytes']=None
  self.resources['scope']='Registered payload pins the existing read buffers; no additional payload copy. Ring mmap is separately counted; unknown kernel registration metadata is null, not zero.'
 def close(self):
  if self.ctx:self.lib.io_destroy(self.ctx);self.ctx=None

class Slot:
 def __init__(self,k):
  self.pages=np.empty((2*k,4096),'u1')
  self.pin=cp.cuda.alloc_pinned_memory(k*132)
  self.raw=np.frombuffer(self.pin,'u1',count=k*132).reshape(k,132)
  self.events=(IoEvent*(2*k))()
  self.details=(IoDetail*(2*k))()
  # Equal startup first-touch for all reserved slots, outside serving timing.
  self.pages[:,0]=0;self.raw.fill(0)

class Engine:
 def __init__(self,a):
  self.a=a;self.k=a.k;self.out=ROOT/a.tag;self.out.mkdir(exist_ok=False)
  layout=np.load(DATA/'imi-layout.npz');self.counts=layout['counts'];self.offsets=layout['offsets']
  centers=np.load(DATA/'imi-centers.npz')['centers'];self.centers=centers
  self.queries=np.memmap(DATA/'query.bin','u1','r',offset=8,shape=(10000,128))
  self.gt=np.memmap(DATA/'gt.bin','<u4','r',offset=8,shape=(10000,100))
  index=SRC/f'resident{a.bits}'
  if a.bits in (6,8):
   audit=json.loads((index/f'full{a.bits}_complete_audit.json').read_text())
   assert audit['exact_parity'] and audit['immutable_sources_pass']
   paths=[index/f'full_pq8x{a.bits}_file{d}.bin' for d in (0,1)]
   hashes=audit['file_sha256']
   books=np.load(SRC/'resident6'/('pq8x6_centroids_canonical.npy' if a.bits==6 else 'pq8bit/centroids_canonical.npy')).reshape(8,1<<a.bits,16)
  else:raise ValueError('unqualified codec')
  self.router=FrozenMIQ317(centers,hashlib.sha256(centers.tobytes()).hexdigest())
  starts=[np.r_[0,np.cumsum(self.counts[d::2])] for d in (0,1)]
  self.p=ResidentProducer(a.bits,paths,books,self.counts,starts,centers,max_r=self.k,reserve_bytes=32*1024**2,expected_file_sha=hashes)
  self.top=cp.empty(10,'u8');self.local=cp.empty(10*((self.k+255)//256),'u8')
  EXACT.compile();LOCAL.compile();TOP10.compile()
  self.serving=OrdinaryServing(self.p,self.k,'custom')
  self.p.snap('native_pipeline_device_state')
  self.slots=[Slot(self.k) for _ in range(a.active)]
  self.io=NativeIO(a.workers,a.cache_mb,a.backend,a.inflight)
  self.io_pool=ThreadPoolExecutor(a.active,thread_name_prefix='io_query')
  self.pending=queue.Queue();self.ready=queue.Queue();self.free=queue.Queue()
  for i in range(a.active):self.free.put(i)
  self.done=[];self.rows=[];self.io_events=[];self.demands=[];self.io_details=[];self.profile_queries=0;self.total=0;self.completed=0
  self.source_hashes={str(x):sha(x) for x in [Path(__file__),ROOT/'native_io.cpp',ROOT/'native_io.so',ROOT/'raw_uring.hpp',SRC/'ordinary_serving.py',SRC/'adaptive_native_producer.py',Path(frozen_miq_router.__file__),SRC/'bounded_select.py',SRC/'radix_select.py',SRC/'tiled_select.py']}
  snapshot=self.out/'source';snapshot.mkdir()
  for src in self.source_hashes:shutil.copy2(src,snapshot/Path(src).name)
  self.manifest=dict(args=vars(a),host=socket.gethostname(),source_sha256=self.source_hashes,
   device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),cupy=cp.__version__,cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
   source_code_sha256=self.p.actual_file_sha,layout_sha256=sha(DATA/'imi-layout.npz'),centers_sha256=sha(DATA/'imi-centers.npz'),
   memory=self.p.ledger,serving_memory=self.serving.memory(),host_slot_bytes=sum(s.pages.nbytes+np.frombuffer(s.pin,'u1').nbytes+C.sizeof(s.events)+C.sizeof(s.details) for s in self.slots),
   cache_cap_bytes=a.cache_mb*1024**2,io_worker_buffer_cap_bytes=a.workers*256*4096,
   io_resources=self.io.resources,
   diagnostics=dict(max_profiled_requests=96,profile_selection='first16 then every32nd request, capped96',max_retained_event_bytes=96*2*self.k*(C.sizeof(IoEvent)+C.sizeof(IoDetail)),scope='fixed diagnostic cap separate from serving workspace; profiling-off uses old io_read ABI without fine CPU clocks'),
   scope='Measured CPU-routed native GPU ANN + dual-NVMe O_DIRECT, not HBF or GPU-initiated I/O',
   startup='Full-corpus load/hash, compilation, persistent state allocation outside warm serving',
   gpu_clock='CUDA event durations; host monotonic envelopes are separate, no synthetic absolute CUDA timeline')
  write(self.out/'manifest.json',self.manifest)
  self.ref_checked=0
 def produce(self,r):
  p=self.p;r['producer_start_ns']=ns();cpu=time.thread_time_ns();qi=r['qid']
  cells,_=self.router.route(self.queries[qi]);cells=cells.copy();q=self.queries[qi].astype('f4')
  r['route_done_ns']=ns();r['route_cpu_ns']=time.thread_time_ns()-cpu;cpu=time.thread_time_ns();b=cp.cuda.Event();e=cp.cuda.Event()
  b.record(p.stream);self.serving.run(cells,q);e.record(p.stream);e.synchronize()
  r['candidate_ready_ns']=ns();r['producer_cpu_ns']=time.thread_time_ns()-cpu;r['producer_cuda_ms']=cp.cuda.get_elapsed_time(b,e);cpu=time.thread_time_ns()
  positions=self.serving.positions();r['candidate_export_done_ns']=ns();r['export_cpu_ns']=time.thread_time_ns()-cpu;cpu=time.thread_time_ns()
  ends=np.r_[0,np.cumsum(self.counts[cells])]
  which=np.searchsorted(ends[1:],positions,side='right');cs=cells[which].astype('i8');local=positions.astype('i8')-ends[which]
  offsets=self.offsets[cs].astype('i8')*4096+local*132
  within=np.ascontiguousarray(offsets%4096,dtype='i8');keys=(cs%2)*(1<<38)+offsets//4096
  crossing=within+132>4096
  page_keys=np.unique(np.concatenate((keys,keys[crossing]+1))).astype('u8')
  indices=np.ascontiguousarray(np.searchsorted(page_keys,keys),dtype='i8')
  r['descriptor_done_ns']=ns();r['descriptor_cpu_ns']=time.thread_time_ns()-cpu;r['candidate_count']=len(positions);r['page_count']=len(page_keys);r['scanned_codes']=int(ends[-1]);r['producer_kind']=self.serving.last_kind
  r['_page_keys']=page_keys;r['_within']=within;r['_indices']=indices;r['_q']=q
  r['candidate_position_sha256']=hashlib.sha256(positions.tobytes()).hexdigest()
  r['page_key_sha256']=hashlib.sha256(page_keys.tobytes()).hexdigest()
  if (self.a.demands and len(self.demands)<1024) or (self.a.trace and r['rid']<self.a.trace_queries):
   self.demands.append(dict(rid=r['rid'],qid=qi,cells=cells,positions=positions,page_keys=page_keys,within=within,page_indices=indices))
  r['_profile']=self.a.profile and self.profile_queries<96 and (r['rid']<16 or r['rid']%32==0)
  if r['_profile']:self.profile_queries+=1
  r['io_submit_ns']=ns()
  self.io_pool.submit(self.fetch,r)
 def fetch(self,r):
  try:
   s=self.slots[r['slot']];keys=r['_page_keys'];st=IoStats();tel=IoTelemetry()
   r['io_thread_start_ns']=ns()
   if r['_profile']:
    rc=self.io.lib.io_read_ex(self.io.ctx,keys.ctypes.data,len(keys),s.pages.ctypes.data,self.a.gap,self.a.extent,C.byref(st),s.events,len(s.events),C.byref(tel),s.details,len(s.details))
   else:
    rc=self.io.lib.io_read(self.io.ctx,keys.ctypes.data,len(keys),s.pages.ctypes.data,self.a.gap,self.a.extent,C.byref(st),None,0)
   r['io_return_ns']=ns();assert rc==0 and st.error==0,('pread error',rc,st.error)
   r['io_stats']={name:int(getattr(st,name)) for name,_ in IoStats._fields_}
   r['io_telemetry']={name:int(getattr(tel,name)) for name,_ in IoTelemetry._fields_} if r['_profile'] else None
   if r['_profile']:
    assert tel.details_written==st.events_written==st.extents
    r['_detail_bytes']=C.string_at(C.addressof(s.details),tel.details_written*C.sizeof(IoDetail))
    r['_all_event_bytes']=C.string_at(C.addressof(s.events),st.events_written*C.sizeof(IoEvent))
   if self.a.trace and r['rid']<self.a.trace_queries and r['_profile']:
    r['_events_bytes']=C.string_at(C.addressof(s.events),st.events_written*C.sizeof(IoEvent))
   r['gather_call_start_ns']=ns();cpu=time.thread_time_ns();self.io.lib.gather_records(s.pages.ctypes.data,r['_indices'].ctypes.data,r['_within'].ctypes.data,s.raw.ctypes.data,self.k)
   r['gather_cpu_ns']=time.thread_time_ns()-cpu
   r['gather_call_wall_ns']=ns()-r['gather_call_start_ns']
   r['gather_done_ns']=ns();r['consumer_enqueue_ns']=ns();self.ready.put(r)
  except BaseException as ex:r['_error']=repr(ex);r['consumer_enqueue_ns']=ns();self.ready.put(r)
 def consume(self,r):
  r['consumer_start_ns']=ns();cpu=time.thread_time_ns();assert '_error' not in r,r.get('_error')
  p=self.p;s=self.slots[r['slot']];n=self.k
  a=cp.cuda.Event();b=cp.cuda.Event();c=cp.cuda.Event()
  with p.stream:
   a.record(p.stream)
   p.q.set(r['_q'],stream=p.stream)
   cp.cuda.runtime.memcpyAsync(p.raw_records.data.ptr,s.raw.ctypes.data,s.raw.nbytes,cp.cuda.runtime.memcpyHostToDevice,p.stream.ptr)
   b.record(p.stream)
   EXACT(((n+255)//256,),(256,),(p.raw_records,p.q,np.int32(n),p.raw_distances))
   LOCAL(((n+255)//256,),(256,),(p.raw_distances,np.int32(n),self.local))
   TOP10((1,),(256,),(self.local,np.int32(self.local.size),self.top))
   c.record(p.stream)
  c.synchronize();r['consumer_gpu_done_ns']=ns()
  r['h2d_cuda_ms']=cp.cuda.get_elapsed_time(a,b);r['consumer_cuda_ms']=cp.cuda.get_elapsed_time(b,c)
  keys=cp.asnumpy(self.top,stream=p.stream);ids=(keys&np.uint64(0xffffffff)).astype('u4')
  r['done_ns']=ns();r['consumer_cpu_ns']=time.thread_time_ns()-cpu;r['output_ids']=ids.tolist();r['output_distances']=(keys>>np.uint64(32)).tolist()
  r['hits']=int(np.isin(ids,self.gt[r['qid'],:10]).sum());r['success']=True
  # Diagnostic verification is outside query endpoint; validation runs only.
  if r['rid']<self.a.verify:
   raw_ids=s.raw[:,:4].copy().reshape(-1).view('<u4');v=s.raw[:,4:].astype('i4');d=np.sum((v-self.queries[r['qid']].astype('i4'))**2,axis=1,dtype='u8')
   ref=(d<<np.uint64(32))|raw_ids.astype('u8');expected=np.sort(ref)[:10]
   assert np.array_equal(keys,expected),'GPU consumer does not match CPU integer rerank'
   base=np.memmap(DATA/'base.bin','u1','r',offset=8,shape=(1000000000,128))
   pick=np.linspace(0,n-1,16,dtype='i8')
   assert np.array_equal(base[raw_ids[pick]],s.raw[pick,4:]),'raw address/ID mismatch'
   del base;self.ref_checked+=1;r['cpu_reference_equal']=True
  if '_events_bytes' in r:self.io_events.append((r['rid'],r.pop('_events_bytes')))
  if '_detail_bytes' in r:self.io_details.append((r['rid'],r.pop('_detail_bytes'),r.pop('_all_event_bytes')))
  for key in list(r):
   if key.startswith('_'):del r[key]
  self.rows.append(r);self.completed+=1;self.free.put(r['slot'])
  if self.completed%32==0:print('DONE',self.completed,flush=True)
 def run_closed(self,qids):
  self.total=len(qids);start=ns();nextid=0
  while self.completed<self.total:
   try:r=self.ready.get_nowait()
   except queue.Empty:r=None
   if r is not None:self.consume(r);continue
   if nextid<self.total and not self.free.empty():
    sid=self.free.get();now=ns();r=dict(rid=nextid,qid=int(qids[nextid]),slot=sid,arrival_ns=now,admit_ns=now)
    nextid+=1;self.produce(r);continue
   try:self.consume(self.ready.get(timeout=.01))
   except queue.Empty:pass
  return dict(start_ns=start,end_ns=ns(),kind='closed_loop',total=self.total)
 def run_open(self,qids,rate,duration,seed):
  rng=np.random.default_rng(seed);t=0.;times=[]
  while True:
   t+=float(rng.exponential(1/rate))
   if t>=duration:break
   times.append(t)
  order=rng.permutation(qids);epoch=ns()+1000000000
  arrivals=[dict(rid=i,qid=int(order[i%len(order)]),arrival_ns=epoch+int(t*1e9)) for i,t in enumerate(times)]
  write(self.out/'arrival_schedule.json',dict(arrivals=arrivals,clock_anchor=dict(monotonic_ns=ns(),wall_ns=time.time_ns())))
  self.total=len(arrivals);nextid=0;waiting=[];backlog=[];nextsample=epoch
  while self.completed<self.total or ns()<epoch+int(duration*1e9):
   now=ns()
   while nextid<len(arrivals) and arrivals[nextid]['arrival_ns']<=now:waiting.append(arrivals[nextid]);nextid+=1
   if now>=nextsample:
    backlog.append(dict(time_ns=now,arrived=nextid,completed=self.completed,external_pending=len(waiting),active=self.a.active-self.free.qsize()))
    nextsample=now+100000000
   try:r=self.ready.get_nowait()
   except queue.Empty:r=None
   if r is not None:self.consume(r);continue
   if waiting and not self.free.empty():
    r=waiting.pop(0);r['slot']=self.free.get();r['admit_ns']=ns();self.produce(r);continue
   time.sleep(.00005)
  return dict(start_ns=epoch,end_ns=epoch+int(duration*1e9),drain_end_ns=ns(),kind='open_loop',rate=rate,seed=seed,total=self.total,backlog=backlog)
 def finish(self,window,close=True):
  self.p.stream.synchronize()
  rows=sorted(self.rows,key=lambda x:x['rid'])
  elapsed=(window['end_ns']-window['start_ns'])/1e9
  completed=sum(window['start_ns']<=r['done_ns']<window['end_ns'] for r in rows)
  latency=np.array([(r['done_ns']-r['arrival_ns'])/1e6 for r in rows])
  stages={}
  pairs=dict(admission=('arrival_ns','admit_ns'),producer_queue=('admit_ns','producer_start_ns'),route=('producer_start_ns','route_done_ns'),producer=('route_done_ns','candidate_ready_ns'),export=('candidate_ready_ns','candidate_export_done_ns'),descriptor=('candidate_export_done_ns','descriptor_done_ns'),submit_bridge=('descriptor_done_ns','io_submit_ns'),io_wait=('io_submit_ns','io_thread_start_ns'),io=('io_thread_start_ns','io_return_ns'),gather=('io_return_ns','gather_done_ns'),consumer_queue=('consumer_enqueue_ns','consumer_start_ns'),consumer=('consumer_start_ns','done_ns'))
  for name,(a,b) in pairs.items():
   v=np.array([(r[b]-r[a])/1e6 for r in rows]);stages[name]=dict(mean_ms=float(v.mean()),p50_ms=float(np.median(v)),p99_ms=float(np.quantile(v,.99)))
  result=dict(complete=True,window=window,requests=len(rows),completed_in_window=completed,window_qps=completed/elapsed,
   drained_qps=len(rows)/((max(r['done_ns'] for r in rows)-window['start_ns'])/1e9),
   latency_ms=dict(mean=float(latency.mean()),p50=float(np.median(latency)),p95=float(np.quantile(latency,.95)),p99=float(np.quantile(latency,.99))),
   recall_at10=float(np.mean([r['hits'] for r in rows])/10),fraction_recall_ge_09=float(np.mean([r['hits']>=9 for r in rows])),
   stages=stages,cuda_mean_ms={k:float(np.mean([r[k] for r in rows])) for k in ('producer_cuda_ms','h2d_cuda_ms','consumer_cuda_ms')},
   io=dict(read_bytes=sum(r['io_stats']['read_bytes'] for r in rows),page_requests=sum(r['page_count'] for r in rows),cache_hits=sum(r['io_stats']['hits'] for r in rows),extents=sum(r['io_stats']['extents'] for r in rows)),
   cpu_reference_queries=self.ref_checked,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rss_scope='cumulative process peak including startup/prior suite cases',rows=rows)
  detail_dtype=np.dtype([(n,'<u8') for n,_ in IoDetail._fields_]);event_dtype=np.dtype([(n,'<u8') for n,_ in IoEvent._fields_])
  details=np.concatenate([np.frombuffer(b,dtype=detail_dtype) for _,b,_ in self.io_details]) if self.io_details else np.empty(0,detail_dtype);events=np.concatenate([np.frombuffer(b,dtype=event_dtype) for _,_,b in self.io_details]) if self.io_details else np.empty(0,event_dtype);rids=np.concatenate([np.full(len(b)//C.sizeof(IoDetail),rid,dtype='u8') for rid,b,_ in self.io_details]) if self.io_details else np.empty(0,'u8')
  np.savez_compressed(self.out/'native_detail.npz',rids=rids,details=details,events=events)
  def dist(v):return dict(mean=float(np.mean(v)),p50=float(np.median(v)),p99=float(np.quantile(v,.99)),max=float(np.max(v))) if len(v) else dict(mean=0,p50=0,p99=0,max=0)
  sampled=[r for r in rows if r['io_telemetry'] is not None];denom=max(1,len(sampled))
  result['native_diagnostics']=dict(profiled_requests=len(sampled),profiled_rids=[r['rid'] for r in sampled],extents=len(details),scope='Only declared bounded samples. Measured thread CPU excludes other kernel threads/interrupts and uninstrumented dispatch. caller contains build/submit/drain; do not add nested fields. copy and cache_put are separate. uring CPU shares are batch-accounted. eligible-to-admitted includes sequential submission, not pure credit blocking. Completion proxy includes kernel/device wait and scheduling, never NAND-only time.',thread_cpu_ms_per_sampled_query={key:sum(r['io_telemetry'][key] for r in sampled)/denom/1e6 for key in ('caller_cpu_ns','build_cpu_ns','submit_cpu_ns','credit_wait_cpu_ns','drain_wait_cpu_ns')},worker_cpu_ms_per_sampled_query={key:float(details[key].sum())/denom/1e6 for key in ('read_cpu_ns','copy_cpu_ns','cache_put_cpu_ns','submit_cpu_share_ns','reap_cpu_share_ns')},per_disk={str(d):dict(extents=int(np.sum(events['disk']==d)),eligible_to_admitted_ms=dist((details['admitted_ns'][events['disk']==d]-details['eligible_ns'][events['disk']==d])/1e6),native_queue_ms=dist((events['start_ns'][events['disk']==d]-details['admitted_ns'][events['disk']==d])/1e6),completion_proxy_ms=dist((events['read_end_ns'][events['disk']==d]-events['read_begin_ns'][events['disk']==d])/1e6),read_cpu_ms=dist(details['read_cpu_ns'][events['disk']==d]/1e6)) for d in (0,1)})
  result['host_stage_cpu_ms_per_query']={key:float(np.mean([r[key] for r in rows]))/1e6 for key in ('route_cpu_ns','producer_cpu_ns','export_cpu_ns','descriptor_cpu_ns','gather_cpu_ns','consumer_cpu_ns')}
  result['recording_and_gather']=dict(recording_mean_ms=float(np.mean([r['gather_call_start_ns']-r['io_return_ns'] for r in rows]))/1e6,gather_call_mean_ms=float(np.mean([r['gather_call_wall_ns'] for r in rows]))/1e6,demand_payload_bytes=sum(v.nbytes for d in self.demands for v in d.values() if isinstance(v,np.ndarray)),scope='gather stage envelope includes recording; these fields separate recording from actual gather call. Demand payload retained under declared cap.')
  assert self.source_hashes=={p:sha(p) for p in self.source_hashes},'source changed during run'
  write(self.out/'results.json',result)
  if self.a.demands:
   for d in self.demands:np.savez_compressed(self.out/f"request_{d['rid']}_demands.npz",**d)
  if self.a.trace:
   events=[]
   for rid,blob in self.io_events:
    array=(IoEvent*(len(blob)//C.sizeof(IoEvent))).from_buffer_copy(blob)
    events.extend(dict(rid=rid,**{name:int(getattr(e,name)) for name,_ in IoEvent._fields_}) for e in array)
   write(self.out/'io_events.json',events)
   for d in self.demands:np.savez(self.out/f"request_{d['rid']}_demands.npz",**d)
   chrome=[]
   for r in rows[:self.a.trace_queries]:
    for name,(a,b) in pairs.items():chrome.append(dict(name=name,cat='host',ph='X',ts=r[a]/1000,dur=(r[b]-r[a])/1000,pid=1,tid=r['slot'],args=dict(qid=r['qid'],rid=r['rid'])))
   for e in events:chrome.append(dict(name='pread',cat='actual_nvme',ph='X',ts=e['read_begin_ns']/1000,dur=(e['read_end_ns']-e['read_begin_ns'])/1000,pid=2,tid=e['worker'],args=dict(rid=e['rid'],disk=e['disk'],bytes=e['length_pages']*4096)))
   write(self.out/'timeline.json',dict(traceEvents=chrome,displayTimeUnit='ms'))
  print(json.dumps({k:v for k,v in result.items() if k not in ('rows','window')}),flush=True)
  if close:self.close()
  return result
 def close(self):
  self.io_pool.shutdown(wait=True);self.p.stream.synchronize();self.io.close();self.serving.close()
 def abort(self,ex):
  self.io_pool.shutdown(wait=True)
  write(self.out/'invalid.json',dict(complete=False,error=repr(ex),completed=self.completed,expected=self.total,rows=self.rows,scope='aborted run, unfinished requests retained in expected count; not a valid performance point'))
  self.p.stream.synchronize();self.io.close();self.serving.close()

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--bits',type=int,default=6);ap.add_argument('--k',type=int,default=50000)
 ap.add_argument('--backend',type=int,default=0);ap.add_argument('--inflight',type=int,default=16);ap.add_argument('--demands',action='store_true');ap.add_argument('--profile',action=argparse.BooleanOptionalAction,default=True)
 ap.add_argument('--active',type=int,default=4);ap.add_argument('--workers',type=int,default=16);ap.add_argument('--cache-mb',type=int,default=0);ap.add_argument('--gap',type=int,default=0);ap.add_argument('--extent',type=int,default=64)
 ap.add_argument('--start',type=int,default=0);ap.add_argument('--count',type=int,default=64);ap.add_argument('--rate',type=float,default=0);ap.add_argument('--duration',type=float,default=10);ap.add_argument('--seed',type=int,default=20261118)
 ap.add_argument('--verify',type=int,default=0);ap.add_argument('--trace',action='store_true');ap.add_argument('--trace-queries',type=int,default=8)
 a=ap.parse_args();assert 1<=a.active<=8 and 1<=a.workers<=32 and 0<=a.cache_mb<=1024 and 1<=a.extent<=256
 assert 0<=a.start and a.start+a.count<=10000 and a.verify>=0
 engine=Engine(a);qids=np.arange(a.start,a.start+a.count)
 try:
  # Startup warmup uses existing development query only, real I/O and consumer.
  engine.run_closed([1793,111]);engine.rows=[];engine.io_events=[];engine.io_details=[];engine.profile_queries=0;engine.demands=[];engine.completed=0;engine.ref_checked=0
  if a.rate:
   assert a.verify==0,'CPU reference checks are correctness runs only'
   window=engine.run_open(qids,a.rate,a.duration,a.seed)
  else:window=engine.run_closed(qids)
  engine.finish(window)
 except BaseException as ex:engine.abort(ex);raise
