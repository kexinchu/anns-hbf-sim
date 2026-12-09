"""Remote native-cuVS/VMM quality gate. Shared2GiB GPU/16GiB pinned budget.
Uniform placement is support/calibration screening, not learned-cache evidence.
"""
import argparse,ctypes as ct,gc,hashlib,json,os,socket,struct,subprocess,threading,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--graph',required=True);p.add_argument('--pq',required=True);p.add_argument('--codes-mib',type=int,default=1408);p.add_argument('--graph-mib',type=int,default=128);p.add_argument('--raw-mib',type=int,default=0);p.add_argument('--K',type=int,default=1024);p.add_argument('--R',type=int,default=1024);p.add_argument('--L',type=int,default=1024);p.add_argument('--width',type=int,default=1);p.add_argument('--feed',choices=['vector','page'],default='vector');p.add_argument('--tiny',action='store_true');p.add_argument('--reps',type=int,default=1);p.add_argument('--profile',action='store_true');p.add_argument('--algo',choices=['multi_cta','single_cta'],default='multi_cta');p.add_argument('--placement-manifest',required=True);p.add_argument('--arm',required=True);p.add_argument('--mode',choices=['calibrate','test','profile'],default='calibrate');p.add_argument('--freeze');a=p.parse_args()
assert a.mode=='test' and not a.tiny and a.algo=='multi_cta';a.reps=1;a.profile=False
TRACE_PARENT_SOURCE_SHA='675c0558151a511d5a03cbad0a20ad5253f36adef587d3a46d1b3a4b86cec345'
assert socket.gethostname().split('.')[0]=='cloudsys01';assert a.K>=a.R>=10 and a.L>=a.K and min(a.codes_mib,a.graph_mib,a.raw_mib)>=0
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');out=Path(a.out);out.mkdir(exist_ok=False)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(64<<20),b''):h.update(block)
 return h.hexdigest()
source=json.loads((root/'dataset32m_manifest.json').read_text());assert source['complete'] and (source['rows'],source['dim'])==(32000000,512)
assert sha(source['query_path'])==source['query_sha256']=='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
checked={}
for directory in [Path(a.graph),Path(a.pq)]:
 art=json.loads((directory/'artifact_manifest.json').read_text());assert art['complete']
 assert art['build']['rows']==(65536 if a.tiny else 32000000)
 parent_identity=json.loads((directory.parent/'identity.json').read_text())
 assert parent_identity[str(root/'dataset32m_manifest.json')]==sha(root/'dataset32m_manifest.json')
 for item in art['artifacts']:
  path=Path(item['path']);assert path.parent.resolve()==directory.resolve() and path.stat().st_size==item['bytes']
  assert sha(path)==item['sha256'];checked[str(path)]=item['sha256']
if not a.tiny:
 gtmeta=json.loads((root/'gt32m_cuvs/gt_manifest.json').read_text());ident=gtmeta['identity'];assert gtmeta['complete'] and (ident['N'],ident['D'])==(32000000,512)
 assert ident['base_sha256']==source['base_sha256'] and ident['query_sha256']==source['query_sha256'] and ident['dataset_manifest_sha256']==sha(root/'dataset32m_manifest.json')
 assert ident['split']=={'training':[0,4096],'calibration':[4096,4608],'test':[4608,8704]}
 assert sha(root/'gt32m_cuvs/strict_gt_ids_8704.npy')==gtmeta['strict_gt_ids_sha256']=='06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599'
freeze_paths=[Path(path) for path in checked]+[Path(__file__),Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203/trace-build004/libserve_mapped_trace_bridge.so'),Path(source['base_path']),Path(source['query_path'])]
file_stats={str(path):(path.stat().st_size,path.stat().st_mtime_ns) for path in freeze_paths}
pre_code_sha={str(path):sha(path) for path in freeze_paths if path.name in (Path(__file__).name,'libserve_mapped_trace_bridge.so')}
placement_path=Path(a.placement_manifest).resolve();placement=json.loads(placement_path.read_text())
assert placement['complete'] and placement['query_rows']==[0,4096]
assert placement['identity']['dataset_manifest_sha256']==sha(root/'dataset32m_manifest.json')
assert placement['identity']['query_sha256']==source['query_sha256']
assert placement['identity']['graph_sha256']==checked[str(Path(a.graph)/'graph.matrix')]
assert placement['identity']['pq_artifact_manifest_sha256']==sha(Path(a.pq)/'artifact_manifest.json')
assert all(placement['parameters'][k]==getattr(a,k) for k in ['K','R','L','width'])
assert placement['parameters']['algo'].lower()==a.algo and placement['parameters']['B']==128
assert placement['parameters']['candidate_contract'] in ('up_to_R_valid_uintmax_fltmax_padding_min10','up_to1024_valid_exact_UINTMAX_FLTMAX_tail_at_least10')
if placement['parameters']['candidate_contract']=='up_to1024_valid_exact_UINTMAX_FLTMAX_tail_at_least10':assert a.K==a.R==1024
assert placement['placement_capacity_bytes']==1536<<20
selected_files={}
for kind in ['code','graph','raw']:
 rel=a.arm+'/'+kind+'_chunks.u32';path=placement_path.parent/rel
 assert sha(path)==placement['files'][rel]['sha256'] and path.stat().st_size==placement['files'][rel]['bytes']
 selected_files[kind]=path;file_stats[str(path)]=(path.stat().st_size,path.stat().st_mtime_ns)
file_stats[str(placement_path)]=(placement_path.stat().st_size,placement_path.stat().st_mtime_ns)
counts=placement['metrics'][a.arm]['selected_counts']
assert a.codes_mib*1024**2==counts['code']*(2<<20) and a.graph_mib*1024**2==counts['graph']*(2<<20) and a.raw_mib*1024**2==counts['raw']*4096
frozen_configuration=dict(K=a.K,R=a.R,L=a.L,width=a.width,feed=a.feed,algo=a.algo,codes_mib=a.codes_mib,graph_mib=a.graph_mib,raw_mib=a.raw_mib,arm=a.arm,placement_sha256=sha(placement_path),graph_manifest_sha256=sha(Path(a.graph)/'artifact_manifest.json'),pq_manifest_sha256=sha(Path(a.pq)/'artifact_manifest.json'))
if a.mode!='calibrate':
 assert a.freeze,'Test/profile requires independently frozen calibration gate'
 frozen=json.loads(Path(a.freeze).read_text());assert frozen['complete'] and frozen['eligible'] and frozen['queries']==[4096,4608] and len(frozen['quality'])>=3 and all(x['recall']>=.965 for x in frozen['quality'])
 assert frozen['frozen_configuration']==frozen_configuration
 assert TRACE_PARENT_SOURCE_SHA in frozen['pre_code_sha'].values(),'Trace parent source differs from frozen production endpoint'
 assert all(sha(path)==value for path,value in frozen['pre_code_sha'].items()),'Frozen production source/library changed before tracing'
(out/'input_gate.json').write_text(json.dumps(dict(complete=True,matrix_sha256=checked,base_sha256=source['base_sha256'],query_sha256=source['query_sha256']),indent=2))
(out/'source.py').write_bytes(Path(__file__).read_bytes())
(out/'libserve_mapped_trace_bridge.so').write_bytes(Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203/trace-build004/libserve_mapped_trace_bridge.so').read_bytes())
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def guard():
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 assert not [s for s in rows if s.split(',')[0].strip()==uuid and int(s.split(',')[1])!=os.getpid()],'Foreign GPU1 context'
for _ in range(30):guard();time.sleep(2)
os.environ['CUDA_VISIBLE_DEVICES']='1'
def watch():
 while True:
  time.sleep(2)
  try:guard()
  except Exception as e:(out/'interrupted.json').write_text(str(e));os._exit(72)
threading.Thread(target=watch,daemon=True).start()
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
lib=ct.CDLL(str(out/'libserve_mapped_trace_bridge.so'))
lib.nav_error.restype=ct.c_char_p
lib.nav_create.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int64,ct.c_int64];lib.nav_create.restype=ct.c_void_p
lib.nav_allocate.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_size_t];lib.nav_allocate.restype=ct.c_void_p
lib.nav_free.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_size_t]
lib.nav_search.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_size_t,ct.c_size_t,ct.c_int]
lib.nav_stats.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint64)];lib.nav_host_reserve.argtypes=[ct.c_void_p,ct.c_size_t]
cp.cuda.runtime.free(0);initial_free,initial_total=cp.cuda.runtime.memGetInfo();context_baseline=initial_total-initial_free
assert a.graph_mib%2==a.codes_mib%2==0
for kind,env in [('graph','NAV_GRAPH_CHUNKS'),('code','NAV_CODE_CHUNKS')]:
 values=np.fromfile(selected_files[kind],dtype='<u4');assert len(values)==counts[kind] and len(np.unique(values))==len(values)
 text_path=out/(kind+'_chunks.txt');text_path.write_text(''.join(str(int(v))+'\n' for v in values));os.environ[env]=str(text_path)
handle=lib.nav_create(a.graph.encode(),a.pq.encode(),a.graph_mib//2,a.codes_mib//2);assert handle,lib.nav_error()
def allocate(size,stream):
 ptr=lib.nav_allocate(handle,size,stream.__cuda_stream__()[1])
 if not ptr and size:raise MemoryError(lib.nav_error().decode())
 return ptr or 0
def deallocate(ptr,size,stream):assert lib.nav_free(handle,ptr,size,stream.__cuda_stream__()[1])==0
mr=rmm.mr.CallbackMemoryResource(allocate,deallocate);rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
def stats():
 values=(ct.c_uint64*6)();assert lib.nav_stats(handle,values)==0,lib.nav_error()
 assert values[0]<=1984<<20 and values[2]<=1984<<20 and values[1]<=16<<30 and values[5]<=16<<30 and values[3]==2<<20
 assert int(values[4])-context_baseline<=2<<30,'Sampled physical delta exceeds2GiB'
 return dict(shared_device_current=int(values[0]),shared_pinned_host_current=int(values[1]),shared_pinned_host_peak=int(values[5]),shared_device_peak=int(values[2]),grain=int(values[3]),physical_sample_used=int(values[4]),physical_sample_delta_from_initial_context=int(values[4])-context_baseline)
lib.nav_trace_init.argtypes=[ct.c_void_p,ct.c_size_t];lib.nav_trace_reset.argtypes=[ct.c_void_p,ct.c_uint32];lib.nav_trace_save.argtypes=[ct.c_void_p,ct.c_char_p,ct.c_uint32,ct.POINTER(ct.c_uint64)]
assert lib.nav_trace_init(handle,(1024<<20)//24)==0,lib.nav_error()
initial_navigation_memory=stats()
if a.tiny:
 assert not lib.nav_allocate(handle,2<<30,0),'Shared cap must reject oversized allocation'
 assert stats()['shared_device_current']==initial_navigation_memory['shared_device_current']
def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
manifest=json.loads((root/'dataset32m_manifest.json').read_text());raw=fbin(manifest['base_path']);queries=fbin(manifest['query_path'])
with open(Path(a.graph)/'graph.matrix','rb') as f:N,degree,item=struct.unpack('<QQQ',f.read(24))
assert N<=len(raw);raw=raw[:N];pages=raw.reshape(N//2,1024)
B=128;block=256
cache_count=min(a.raw_mib*1024**2//4096,len(pages));cache_pages=np.fromfile(selected_files['raw'],dtype='<u4').astype(np.int64);assert len(cache_pages)==cache_count and np.all(cache_pages[1:]>cache_pages[:-1]) and np.all(cache_pages<len(pages))
cache=cp.empty((cache_count,1024),dtype=cp.float32);staging=cp.empty((B*block*2,512),dtype=cp.float32)
pinbytes=B*block*1024*4+B*512*4;assert lib.nav_host_reserve(handle,pinbytes)==0,lib.nav_error()
pin=cp.cuda.alloc_pinned_memory(B*block*1024*4);hv=np.frombuffer(pin,dtype='f4').reshape(B*block*2,512)
qpin=cp.cuda.alloc_pinned_memory(B*512*4);hq=np.frombuffer(qpin,dtype='f4').reshape(B,512)
for start in range(0,cache_count,B*block):
 count=min(B*block,cache_count-start);np.take(pages,cache_pages[start:start+count],axis=0,out=hv.reshape(-1,1024)[:count]);cache[start:start+count].set(hv.reshape(-1,1024)[:count]);cp.cuda.get_current_stream().synchronize()
q=cp.empty((B,512),dtype=cp.float32);ids=cp.empty((B,a.K),dtype=cp.uint32);approx=cp.empty((B,a.K),dtype=cp.float32);scores=cp.empty((B,a.R),dtype=cp.float32);mapping=cp.empty((B*block,),dtype=cp.int32)
kernel=cp.RawKernel(r'''extern "C" __global__ void score(const float*cache,const float*miss,const int*src,const float*q,float*out,int b,int c,int R,int start){int w=(blockIdx.x*256+threadIdx.x)/32,l=threadIdx.x%32;if(w>=b*c)return;int qi=w/c,j=w%c,s=src[w];if(s==(-2147483647-1)){if(l==0)out[qi*R+start+j]=3.402823466e+38F;return;}const float*x=s>=0?cache+(long long)s*512:miss+(long long)(-s-1)*512;float v=0;for(int d=l;d<512;d+=32){float z=x[d]-q[qi*512+d];v=fmaf(z,z,v);}for(int z=16;z;z/=2)v+=__shfl_down_sync(0xffffffff,v,z);if(l==0)out[qi*R+start+j]=v;}''','score')
def ordered_keys(dist,indices):
 bits=cp.where(dist==0,cp.uint32(0),dist.view(cp.uint32));ordered=bits^cp.where((bits>>31)!=0,cp.uint32(0xffffffff),cp.uint32(0x80000000));keys=(ordered.astype(cp.uint64)<<cp.uint64(32))|indices.astype(cp.uint64);return cp.where(indices==np.iinfo(np.uint32).max,cp.uint64(0xffffffffffffffff),keys)
copy_done=cp.cuda.Event(disable_timing=True)
push=lambda name:cp.cuda.nvtx.RangePush(name) if a.profile else None
pop=lambda:cp.cuda.nvtx.RangePop() if a.profile else None
profile_events=[]
topk_events=[]
def refine(hostids,validate=False,device_ids=None):
 copy_pending=False
 traffic=dict(requested_vector_count=int((hostids<N).sum()),padding_slots=int((hostids>=N).sum()),cold_request_count=0,requested_vector_bytes=int((hostids<N).sum()*2048),unique_miss_vector_bytes=0,staged_h2d_bytes=0,cold_page_deliveries=0,cache_hit_requests=0);cold_all=[]
 for lo in range(0,a.R,block):
  if copy_pending:copy_done.synchronize()  # pinned hv and prior sm may only be reused after H2D completes
  push('cache_lookup')
  count=min(block,a.R-lo);wanted=hostids[:,lo:lo+count].reshape(-1).astype(np.int64);wanted_pages=wanted//2
  valid_wanted=wanted<N;slots=np.searchsorted(cache_pages,wanted_pages);hit=(slots<cache_count)&valid_wanted
  if cache_count:hit &= cache_pages[np.minimum(slots,cache_count-1)]==wanted_pages
  sm=np.full(len(wanted),np.iinfo(np.int32).min,dtype=np.int32);sm[hit]=(slots[hit]*2+wanted[hit]%2).astype('i4')
  cold=valid_wanted&~hit;cold_ids=wanted[cold];cold_pages=np.unique(cold_ids//2);cold_all.append(cold_pages);traffic['cache_hit_requests']+=int(hit.sum());traffic['cold_request_count']+=int(cold.sum());traffic['unique_miss_vector_bytes']+=int(len(np.unique(cold_ids))*2048);traffic['cold_page_deliveries']+=len(cold_pages)
  pop();push('CPU_gather')
  if a.feed=='page':
   np.take(pages,cold_pages,axis=0,out=hv.reshape(-1,1024)[:len(cold_pages)]);transferred=len(cold_pages)*2;sm[cold]=-(np.searchsorted(cold_pages,cold_ids//2)*2+cold_ids%2+1)
  else:
   unique=np.unique(cold_ids);np.take(raw,unique,axis=0,out=hv[:len(unique)]);transferred=len(unique);sm[cold]=-(np.searchsorted(unique,cold_ids)+1)
  pop();push('H2D')
  if transferred:staging[:transferred].set(hv[:transferred])
  mapping[:len(sm)].set(sm);copy_done.record();copy_pending=True;traffic['staged_h2d_bytes']+=transferred*2048
  pop();push('refine_distance')
  if a.profile:
   e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record()
  kernel(((len(wanted)+7)//8,),(256,),(cache,staging,mapping,q,scores,B,count,a.R,lo))
  if a.profile:e1.record();profile_events.append((e0,e1))
  pop()
 traffic['distinct_cold_4k_pages']=int(len(np.unique(np.concatenate(cold_all))))
 push('exact_topk')
 if a.profile:
  kt0=cp.cuda.Event();kt1=cp.cuda.Event();kt0.record()
 dids=cp.asarray(hostids) if device_ids is None else device_ids;keys=ordered_keys(scores,dids);order=cp.argsort(keys,axis=1)[:,:10];danswer=cp.take_along_axis(dids,order,axis=1)
 if a.profile:kt1.record();topk_events.append((kt0,kt1))
 pop();push('output_D2H');answer=danswer.get();pop()
 if validate:
  gs=scores.get();assert np.isfinite(gs).all()
  for qi in range(B):
   ok=hostids[qi]<N;z=np.asarray(raw[hostids[qi][ok]],dtype='f4')-hq[qi];ref=np.full(a.R,np.finfo(np.float32).max,dtype='f4');ref[ok]=np.sum(z*z,axis=1,dtype='f4');assert np.allclose(gs[qi],ref,rtol=3e-6,atol=1e-5),'distance gate'
   expected=hostids[qi][np.lexsort((hostids[qi],gs[qi]))[:10]];assert np.array_equal(expected,answer[qi]),'exact packed-key top-k gate'
 return answer,traffic
trace_files=[];terminal_files=[]
records=[];answers=[];start_query=4096 if a.mode=='calibrate' else 4608;end_query=4608 if a.mode=='calibrate' else (4736 if a.mode=='profile' else 8704)
result=dict(complete=False,candidate_contract='up-to requested R valid candidates; official UINTMAX+FLT_MAX padding masked, at least10 valid; quality thresholds unchanged',records=records,context_baseline_bytes=context_baseline,config=vars(a),queries=[start_query,end_query],placement='training-only LFU fixed placement',frozen_configuration=frozen_configuration,scope='Full batch service includes input H2D, navigation mixed remote reads, candidate D2H, mandatory finite/range/padding safety checks, CPU lookup/gather, raw H2D, exact scores/top-k and output D2H; excludes setup, source hashing, post-output full candidate uniqueness/output correctness audits, artifact writing. Service wall is measured directly, never audit subtraction. Warmup uses calibration queries4096:4224. Timing eligible only with separately confirmed exclusive server. Host cap covers pinned allocations, not pageable CPU arrays; one-shot lifecycle.')
try:
 for rep in range(-1,a.reps):
  if a.mode=='profile' and rep==0:cp.cuda.nvtx.RangePush('capture_region')
  batchanswers=[]
  batchrange=range(4096,4224,B) if rep==-1 else range(start_query,end_query,B)
  for start in batchrange:
   batch_start_ns=time.perf_counter_ns()
   hq[:]=queries[start:start+B];q.set(hq);cp.cuda.get_current_stream().synchronize()
   assert lib.nav_trace_reset(handle,start)==0,lib.nav_error()
   push('navigation_mixed');status=lib.nav_search(handle,q.data.ptr,ids.data.ptr,approx.data.ptr,B,a.K,a.L,a.width,0 if a.algo=='multi_cta' else 1);pop();assert status==0,lib.nav_error()
   trace_path=out/f'events-r{rep}-q{start}.bin';trace_counts=(ct.c_uint64*3)()
   assert lib.nav_trace_save(handle,str(trace_path).encode(),B,trace_counts)==0,lib.nav_error()
   if rep==0:trace_files.append(dict(path=str(trace_path),sha256=sha(trace_path),event_count=int(trace_counts[0]),query_offset=0,payload_offset_bytes=0,graph_events=int(trace_counts[1]),code_events=int(trace_counts[2])))
   push('candidate_D2H');hostall=ids.get();hd=approx.get();pop();valid=hostall<N;sentinel=hostall==np.iinfo(np.uint32).max
   counts=valid.sum(axis=1);nonfinite=int((~np.isfinite(hd)).sum());invalid=int((~(valid|(sentinel&(hd==np.finfo(np.float32).max)))).sum());duplicates=None
   check=dict(rep=rep,query=start,nonfinite=nonfinite,invalid_padding_or_id=invalid,duplicates=None,min_valid=int(counts.min()),valid_counts=counts.tolist(),requested_R_capacity=a.R,minimum_valid=10)
   if nonfinite or invalid or counts.min()<10:
    np.savez(out/f'guardfail-r{rep}-q{start}.npz',raw_ids=hostall,raw_approx=hd,query=hq.copy());result['failed_search_guard']=check
   assert nonfinite==0,f'Nonfinite cuVS distances: {nonfinite}'
   assert invalid==0,f'Unknown padding or out-of-range IDs: {invalid}'
   assert counts.min()>=10,f'Insufficient valid candidates: min={counts.min()} minimum10'
   order=cp.argsort(ordered_keys(approx,ids),axis=1);dchosen=cp.take_along_axis(ids,order[:,:a.R],axis=1);push('candidate_D2H');chosen=dchosen.get();pop();assert ((chosen<N)|(chosen==np.iinfo(np.uint32).max)).all()
   if a.tiny:
    for qi in range(B):assert np.array_equal(chosen[qi],hostall[qi][np.lexsort((hostall[qi],np.where(valid[qi],hd[qi],np.inf)))[:a.R]])
   answer,traffic=refine(chosen,validate=False,device_ids=dchosen)
   batch_service_ns=time.perf_counter_ns()-batch_start_ns
   audit_start_ns=time.perf_counter_ns()
   duplicates=sum(len(row[row<N])-len(np.unique(row[row<N])) for row in hostall);check['duplicates']=int(duplicates)
   assert duplicates==0,f'Duplicate valid cuVS IDs: {duplicates}'
   assert (answer<N).all() and all(len(set(row))==10 for row in answer)
   if rep==-1:
    gs=scores.get()
    for qi in range(B):
     valid_row=chosen[qi]<N;z=np.asarray(raw[chosen[qi][valid_row]],dtype='f4')-hq[qi];expected=np.sum(z*z,axis=1,dtype='f4')
     assert np.allclose(gs[qi][valid_row],expected,rtol=3e-6,atol=1e-5),'Warmup independent distance gate'
     assert np.array_equal(answer[qi],chosen[qi][np.lexsort((chosen[qi],gs[qi]))[:10]]),'Warmup exact top-k gate'
   audit_wall_ns=time.perf_counter_ns()-audit_start_ns
   with (out/'search_validity.jsonl').open('a') as f:f.write(json.dumps(check)+'\n')
   if rep==-1:continue
   terminal_path=out/f'terminal-{start}.npy';np.save(terminal_path,chosen)
   terminal_files.append(dict(path=str(terminal_path),sha256=sha(terminal_path),query_offset=start,query_count=B,query_rows=[start,start+B],same_trace_search=True,invalid_id=4294967295,valid_counts=(chosen<N).sum(axis=1).tolist()))
   batchanswers.append(answer);records.append(dict(service_wall_ns=batch_service_ns,postservice_audit_wall_ns=audit_wall_ns,rep=rep,query=start,effective_R_per_query=(chosen<N).sum(axis=1).tolist(),traffic=traffic,memory=stats()));np.savez(out/f'candidates-r{rep}-q{start}.npz',ids=chosen,answer=answer,raw_ids=hostall,raw_approx=hd)
  if rep>=0:answers.append(np.concatenate(batchanswers))
  if a.mode=='profile' and rep==0:cp.cuda.nvtx.RangePop()
 if a.tiny:
  # Separate real-vector fixture forces both cached and cold sources without altering ANN answers.
  assert cache_count>0
  cached_set=set(cache_pages.tolist());uncached_page=next(i for i in range(len(pages)) if i not in cached_set)
  fixture=np.tile(np.arange(a.R,dtype=np.uint32),(B,1));fixture[:,0]=cache_pages[0]*2;fixture[:,1]=uncached_page*2;fixture[:,-2:]=np.iinfo(np.uint32).max;_,fixture_traffic=refine(fixture,validate=True);assert fixture_traffic['cache_hit_requests']>0 and fixture_traffic['staged_h2d_bytes']>0;result['fixture_traffic']=fixture_traffic
  result['correctness_gate']=True
 assert all((Path(path).stat().st_size,Path(path).stat().st_mtime_ns)==fingerprint for path,fingerprint in file_stats.items()),'Source changed during run'
 assert all(sha(path)==value for path,value in pre_code_sha.items()),'Code/library changed during run'
 result.update(complete=True,records=records,memory=stats(),file_stat_freeze=file_stats,pre_code_sha=pre_code_sha,initial_navigation_memory=initial_navigation_memory);np.save(out/'answers.npy',np.asarray(answers))
 if not a.tiny:
  gtmeta=json.loads((root/'gt32m_cuvs/gt_manifest.json').read_text());assert gtmeta['complete']
  gt=np.load(root/'gt32m_cuvs/strict_gt_ids_8704.npy',mmap_mode='r')[start_query:end_query,:10]
  quality=[]
  for rep,answer in enumerate(answers):
   per=np.asarray([len(set(x)&set(y))/10 for x,y in zip(answer,gt)]);mean=float(per.mean());quality.append(dict(rep=rep,recall=mean,lower95_normal=mean-1.96*float(per.std(ddof=1))/len(per)**.5))
  result['quality']=quality;result['eligible']=all(z['recall']>=(.965 if a.mode=='calibrate' else .96) for z in quality)
 identity_paths=[Path(__file__),Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203/trace-build004/libserve_mapped_trace_bridge.so'),Path(a.graph)/'artifact_manifest.json',Path(a.pq)/'artifact_manifest.json',root/'dataset32m_manifest.json']
 if a.profile:result['data_ready_topk_event_intervals_ms']=[cp.cuda.get_elapsed_time(x,y) for x,y in topk_events];result['data_ready_refine_event_intervals_ms']=[cp.cuda.get_elapsed_time(x,y) for x,y in profile_events];result['event_scope']='stream intervals after data ready, not kernel-active union; navigation is mixed PCIe/GPU execution'
 result['untracked_device_headroom_bytes']=64<<20
 trace_identity=dict(placement['identity']);trace_identity.update(trace_endpoint_sha256=sha(__file__),trace_bridge_sha256=sha('/dev/shm/hbf-nav-budget2g-kec23008-20261203/trace-build004/libserve_mapped_trace_bridge.so'),production_parent_source_sha256=TRACE_PARENT_SOURCE_SHA)
 with open(Path(a.pq)/'codes.matrix','rb') as f:code_header=struct.unpack('<QQQ',f.read(24))
 assert code_header[1] in (68,132) and code_header[2]==1
 reps={'graph':dict(rows=N,row_stride_bytes=degree*4,row_access_bytes=degree*4,logical_bytes=N*degree*4,grain_bytes=2097152,layout='row_major_fixed_stride',access_contract_verified=True),'code':dict(rows=N,row_stride_bytes=code_header[1],row_access_bytes=code_header[1],logical_bytes=N*code_header[1],grain_bytes=2097152,layout='row_major_fixed_stride',access_contract_verified=True)}
 common=dict(complete=True,split='test',query_rows=[4608,8704],identity=trace_identity,parameters=placement['parameters'],same_trace_search=True,actual_placement_sha256=sha(placement_path),arm=a.arm)
 nav=dict(common,overflow=0,trace_passes_per_query=1,event_schema='le_u32_query_cta_round_type_node_reserved_24bytes',event_count=sum(x['event_count'] for x in trace_files),files=trace_files,representations=reps,runtime_gate_passed=True,runtime_gate_sha256=sha('/home/kec23008/hbf-nav-budget2g-2026-12-03/trace-runtime-gate-001.json'),frozen_calibration_sha256=sha(a.freeze),limitations=['Per-arm actual mapped placement and common raw provider executed','Instrumentation may alter shared visited-hash competition','CTA-local rounds are not global barriers or HBF-ready timestamps','Service wall under tracing is not a performance result'])
 (out/'heldout_trace_manifest.json').write_text(json.dumps(nav,indent=2))
 (out/'terminal_manifest.json').write_text(json.dumps(dict(common,files=terminal_files,invalid_id=4294967295,candidate_contract='up_to_R_valid_with_exact_UINTMAX_FLTMAX_tail; at_least10; masked_tail_has_no_raw_demand'),indent=2))
 result['scope']='Instrumentation-only per-arm actual mapped trajectory; not endpoint timing or HBF counterfactual latency'

 result['identity']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in identity_paths}

except Exception as e:result['complete']=False;result['error']=repr(e);raise
finally:
 try:result['memory_at_exit']=stats()
 except Exception as e:result['memory_at_exit_error']=repr(e)
 (out/'summary.json').write_text(json.dumps(result,indent=2))
