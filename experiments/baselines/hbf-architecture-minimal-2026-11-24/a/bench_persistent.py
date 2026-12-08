#!/usr/bin/env python3
"""Native IVF-PQ and actual full-page materialization, not HBF simulation.

P1 reads candidate pages after native PQ search. P2 reads the union of pages
of routed lists, concurrently with the identical native PQ search. The
duplicate explicit centroid route in P2 is timed, not granted for free.
"""
import argparse,gc,hashlib,json,struct,time,resource
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq,brute_force
from persistent_page_store import PageStore
from rate_limited_store import VisibleRateStore

P=argparse.ArgumentParser()
P.add_argument('--index',type=Path,required=True)
P.add_argument('--shared',type=Path,required=True)
P.add_argument('--rank',type=Path,required=True)
P.add_argument('--out',type=Path,required=True)
P.add_argument('--mode',choices=['candidate','block'],required=True)
P.add_argument('--nprobe',type=int,required=True)
P.add_argument('--r',type=int,required=True)
P.add_argument('--lut',choices=['float16','float32'],default='float16')
P.add_argument('--internal-batch',type=int,default=16)
P.add_argument('--start',type=int,default=512)
P.add_argument('--count',type=int,default=128)
P.add_argument('--batch',type=int,default=128)
P.add_argument('--repeats',type=int,default=1)
P.add_argument('--cache-pages',type=int,default=-1)
P.add_argument('--prefault-host',action='store_true')
P.add_argument('--visible-gbps',type=float,default=0)
P.add_argument('--reserve-mib',type=int,default=768)
P.add_argument('--refine',choices=['native','fused','stream'],default='native')
P.add_argument('--gt',type=Path,default=Path('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy'))
P.add_argument('--base',default='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
P.add_argument('--queries',default='/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
a=P.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
cap=8*1024**3
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),cap))
rmm.mr.set_current_device_resource(mr);pool=cp.cuda.MemoryPool(rmm_cupy_allocator);cp.cuda.set_allocator(pool.malloc)
cp.cuda.runtime.free(0);context_free=cp.cuda.runtime.memGetInfo()
def stat():
 c=mr.allocation_counts
 return dict(current=int(c.current_bytes),peak=int(c.peak_bytes),total=int(c.total_bytes),cuda_free_total=cp.cuda.runtime.memGetInfo())
def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
query=fbin(a.queries);gt=np.load(a.gt,mmap_mode='r');assert a.start+a.count<=len(gt)
index=ivf_pq.load(str(a.index));params=ivf_pq.SearchParams(n_probes=a.nprobe,lut_dtype=getattr(np,a.lut),internal_distance_dtype=np.float32,coarse_search_dtype=np.float32,max_internal_batch_size=a.internal_batch)
native_load=stat();labels=np.load(a.shared/'labels.npy',mmap_mode='r')
npages=(len(labels)+1)//2
route_index=None
if a.mode=='block':
 centers=cp.asarray(np.load(a.shared/'centers.npy'));route_index=brute_force.build(centers,metric='sqeuclidean')
 order=cp.asarray(np.load(a.shared/'list_order.npy'),dtype=cp.int64)
 offsets=cp.asarray(np.r_[0,np.cumsum(np.load(a.shared/'list_sizes.npy'))],dtype=cp.int64)
 flags=cp.zeros(npages,cp.int32)
 mark=cp.RawKernel('''extern "C" __global__ void mark(const long long* order,
 const long long* offsets,const long long* lists,int n,int* flags){
 int l=blockIdx.x;if(l>=n)return;long long c=lists[l];
 for(long long j=offsets[c]+threadIdx.x;j<offsets[c+1];j+=blockDim.x)
 atomicExch(flags+order[j]/2,1); }''','mark')

# Warm official search and measure its real temporary memory before sizing cache.
dq=cp.asarray(np.ascontiguousarray(query[:a.batch]))
di=cp.empty((len(dq),a.r),cp.int64);dd=cp.empty_like(di,dtype=cp.float32)
ivf_pq.search(params,index,dq,a.r,neighbors=di,distances=dd);cp.cuda.runtime.deviceSynchronize()
warm_ids=di.get();warm_queries=cp.asnumpy(dq)
if route_index is not None:
 routes=cp.empty((len(dq),a.nprobe),cp.int64);rd=cp.empty_like(routes,dtype=cp.float32)
 brute_force.search(route_index,dq,a.nprobe,neighbors=routes,distances=rd)
 ul=cp.unique(routes);mark((len(ul),),(256,),(order,offsets,ul,np.int32(len(ul)),flags));cp.flatnonzero(flags).get()
 del routes,rd,ul
del dq,di,dd;gc.collect();pool.free_all_blocks()
warm_memory=stat();temporary=max(0,warm_memory['peak']-warm_memory['current'])
# Reserve at least measured native workspace plus fine candidate buffers and
# 768 MiB default safety. All slack is reported; never called fully optimal.
stage_bytes=3*16384*4096;map_bytes=npages*4
fine_reserve=a.batch*a.r*((8+4)*4 if a.refine=='stream' else (512*4+8+4)*2)
reserve=max(a.reserve_mib*1024**2,temporary+fine_reserve)
available=max(0,cap-warm_memory['current']-stage_bytes-map_bytes-reserve)
cache_pages=min(npages,available//4096) if a.cache_pages<0 else a.cache_pages
rank=np.load(a.rank,mmap_mode='r');assert len(rank)>=cache_pages
store=PageStore(a.base,rank,cache_pages)
if a.visible_gbps>0:store=VisibleRateStore(store,a.visible_gbps*1e9)
prefault_meta=dict(enabled=a.prefault_host)
if a.prefault_host:
 pf0=resource.getrusage(resource.RUSAGE_SELF);pt=time.perf_counter_ns();checksum=float(np.sum(store.base[:,0],dtype=np.float64));pf1=resource.getrusage(resource.RUSAGE_SELF)
 prefault_meta.update(seconds=(time.perf_counter_ns()-pt)/1e9,logical_pages=npages,logical_touched_bytes=npages*4,mapping_span_bytes=npages*4096,minor_faults=pf1.ru_minflt-pf0.ru_minflt,major_faults=pf1.ru_majflt-pf0.ru_majflt,checksum=checksum,scope='Readonly touch of one float per logical host page before serving; GPUcache state unchanged')
# Warm the exact requested refinement shape, including native library init and
# custom-kernel compilation, using tune queries only. Static cache is unchanged.
warm_ticket=store.begin(np.unique(warm_ids//2))
store.finish(warm_ticket,warm_ids,warm_queries,refine_mode=a.refine)
del warm_ids,warm_queries;gc.collect()
config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
config.update(rate_gate_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/'shared/rate_limited_store.py').read_bytes()).hexdigest() if a.visible_gbps else None,host_prefault=prefault_meta,allocator='CuPy reuse pool backed by same RMM 8GiB limiter; cached/reserved blocks count against cap',cuda_libraries=sorted(set(line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if ('libcu' in line or 'libnv' in line or 'librmm' in line) and '/' in line)),scope='GPU-native PQ+FP32 refinement and actual host-memory full-page H2D, not HBF/NVMe service',device_cap_bytes=cap,pinned_cap_bytes=1024**3,context_free=context_free,native_load_memory=native_load,warm_memory=warm_memory,workspace_reserve_bytes=reserve,store=store.meta,ready_memory=stat(),candidate_precision=f'native PQ {a.lut} LUT, float32 internal/coarse distances, final FP32 squared L2',index_stat=dict(size=a.index.stat().st_size,mtime_ns=a.index.stat().st_mtime_ns),shared_centers_sha256=hashlib.sha256(np.load(a.shared/'centers.npy').tobytes()).hexdigest(),shared_labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest())
(a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
answers=[];allcand=[];allroutes=[];summaries=[];timeline_rows=[]
with (a.out/'timeline.jsonl').open('w') as timeline:
 for rep in range(a.repeats):
  rep_rows=[];fault_start=resource.getrusage(resource.RUSAGE_SELF);rep_start=time.perf_counter_ns()
  for lo in range(a.start,a.start+a.count,a.batch):
   hi=min(a.start+a.count,lo+a.batch);begin=time.perf_counter_ns()
   dq=cp.asarray(np.ascontiguousarray(query[lo:hi]));di=cp.empty((hi-lo,a.r),cp.int64);dd=cp.empty_like(di,dtype=cp.float32)
   route_begin=time.perf_counter_ns();route_ids=None;pages=None
   if route_index is not None:
    dr=cp.empty((hi-lo,a.nprobe),cp.int64);rd=cp.empty_like(dr,dtype=cp.float32)
    brute_force.search(route_index,dq,a.nprobe,neighbors=dr,distances=rd)
    route_ids=dr.get();ul=cp.unique(dr);flags.fill(0)
    mark((len(ul),),(256,),(order,offsets,ul,np.int32(len(ul)),flags))
    pages=cp.flatnonzero(flags).get().astype(np.int64,copy=False)
    ticket=store.begin(pages)
    del dr,rd,ul
   route_end=time.perf_counter_ns();pq_begin=time.perf_counter_ns();ps=cp.cuda.Event();pe=cp.cuda.Event();ps.record()
   ivf_pq.search(params,index,dq,a.r,neighbors=di,distances=dd);pe.record();candidates=di.get();pe.synchronize();pq_end=time.perf_counter_ns()
   assert candidates.min()>=0 and candidates.max()<len(labels)
   if route_ids is not None:
    for q in range(hi-lo):assert np.isin(labels[candidates[q]],route_ids[q]).all(),'explicit/native route mismatch'
   else:
    pages=np.unique(candidates//2);ticket=store.begin(pages)
   ans,dist,metrics=store.finish(ticket,candidates,dq,refine_mode=a.refine)
   end=time.perf_counter_ns();recall=None
   row=dict(rep=rep,lo=lo,hi=hi,begin_ns=begin,route_begin_ns=route_begin,route_end_ns=route_end,pq_begin_ns=pq_begin,pq_end_ns=pq_end,pq_cuda_event_ms=cp.cuda.get_elapsed_time(ps,pe),end_ns=end,wall_s=(end-begin)/1e9,recall_at10=recall,memory=dict(current=int(mr.allocation_counts.current_bytes),peak=int(mr.allocation_counts.peak_bytes)),**metrics)
   timeline_rows.append(row);rep_rows.append(row)
   answers.append(ans);allcand.append(candidates)
   if route_ids is not None:allroutes.append(route_ids)
   # Per-batch logging and ground-truth evaluation are deferred outside timing.
   del dq,di,dd
  elapsed=(time.perf_counter_ns()-rep_start)/1e9;fault_end=resource.getrusage(resource.RUSAGE_SELF)
  for row,ans in zip(rep_rows,answers[-len(rep_rows):]):
   row['recall_at10']=float(np.mean([len(set(answer).intersection(truth[:10]))/10 for answer,truth in zip(ans,gt[row['lo']:row['hi']])]))
  service=sum(x['wall_s'] for x in rep_rows)
  summary=dict(rep=rep,minor_faults=fault_end.ru_minflt-fault_start.ru_minflt,major_faults=fault_end.ru_majflt-fault_start.ru_majflt,loop_seconds=elapsed,service_seconds=service,service_qps=a.count/service,loop_qps=a.count/elapsed,offline_accounting_seconds=elapsed-service,latency_scope='closed-loop saturated B128 batches by default; no online arrival or batching wait included',recall_at10=sum(x['recall_at10']*(x['hi']-x['lo']) for x in rep_rows)/a.count,actual_h2d_bytes=sum(x['transferred_bytes'] for x in rep_rows),memory=stat())
  summaries.append(summary);print(json.dumps(summary),flush=True)
with (a.out/'timeline.jsonl').open('w') as timeline:
 for row in timeline_rows:timeline.write(json.dumps(row)+'\n')
np.save(a.out/'answers.npy',np.concatenate(answers));np.save(a.out/'candidates.npy',np.concatenate(allcand))
if allroutes:np.save(a.out/'routes.npy',np.concatenate(allroutes))
(a.out/'summary.json').write_text(json.dumps(dict(complete=True,results=summaries,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
