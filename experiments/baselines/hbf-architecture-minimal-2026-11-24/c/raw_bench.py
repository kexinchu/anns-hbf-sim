#!/usr/bin/env python3
"""Arrival-driven C: coarse IVF route, full raw pages, FP32 scan/top10."""
import argparse,gc,hashlib,json,os,struct,time,resource
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--shared',type=Path,required=True);p.add_argument('--rank',type=Path,required=True);p.add_argument('--nprobe',type=int,required=True);p.add_argument('--kernel',choices=['native','sgemm'],required=True);p.add_argument('--count',type=int,default=128);p.add_argument('--start',type=int,default=512);p.add_argument('--batch',type=int,default=128);p.add_argument('--repeats',type=int,default=1);p.add_argument('--cache-pages',type=int,default=-1);p.add_argument('--reserve-mib',type=int,default=768);p.add_argument('--chunk-pages',type=int,default=16384);p.add_argument('--gt',type=Path,default=Path('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy'));a=p.parse_args()
assert not a.out.exists();a.out.mkdir(parents=True);assert os.environ.get('NVIDIA_TF32_OVERRIDE')=='0'
def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
basepath='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin';query=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');gt=np.load(a.gt,mmap_mode='r')
labels=np.load(a.shared/'labels.npy',mmap_mode='r');centers_host=np.load(a.shared/'centers.npy');sizes=np.load(a.shared/'list_sizes.npy');N=len(labels);npages=N//2;assert N%2==0
if not a.rank.exists():
 # Exact per-query page frequency on tune0:512; ties are randomized once with
 # a fixed seed. Every page appears in rank, including unseen pages.
 tq=np.asarray(query[:512]);dist=(tq*tq).sum(1)[:,None]+(centers_host*centers_host).sum(1)[None,:]-2*tq@centers_host.T
 routes=np.argpartition(dist,a.nprobe-1,axis=1)[:,:a.nprobe]
 allowed=np.zeros((512,len(sizes)),np.float32);allowed[np.arange(512)[:,None],routes]=1
 counts=allowed.sum(0);both=allowed.T@allowed
 freq=counts[labels[0::2]]+counts[labels[1::2]]-both[labels[0::2],labels[1::2]]
 rank=np.lexsort((np.random.default_rng(20261124).random(npages),-freq)).astype(np.int64)
 a.rank.parent.mkdir(parents=True,exist_ok=True);np.save(a.rank,rank)
 (a.rank.with_suffix('.json')).write_text(json.dumps(dict(tune='0:512 only',nprobe=a.nprobe,seed=20261124,metric='exact per-query unique raw-page membership frequency',all_pages=len(rank),rank_sha256=hashlib.sha256(rank.tobytes()).hexdigest()),indent=2)+'\n')
 del tq,dist,routes,allowed,counts,both,freq,rank;gc.collect()
cap=8*1024**3;mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),cap));rmm.mr.set_current_device_resource(mr);pool=cp.cuda.MemoryPool(rmm_cupy_allocator);cp.cuda.set_allocator(pool.malloc);cp.cuda.runtime.free(0);context=cp.cuda.runtime.memGetInfo()
# This installed cuVS/CuPy combination has a reproducible cuBLAS load-order
# failure for B128 SGEMM. Initialize the same-size CuPy SGEMM before importing
# cuVS, under the same 8-GiB allocator cap; free warm buffers before cache sizing.
wx=cp.zeros((a.chunk_pages*2,512),cp.float32);wq=cp.zeros((a.batch,512),cp.float32);wd=wq@wx.T;cp.cuda.runtime.deviceSynchronize();del wx,wq,wd;pool.free_all_blocks()
from cuvs.neighbors import brute_force
from page_store_v2 import PageStore
from raw_scanner import RawScanner
def stat():
 c=mr.allocation_counts;return dict(current=int(c.current_bytes),peak=int(c.peak_bytes),total=int(c.total_bytes),cuda_free_total=cp.cuda.runtime.memGetInfo())
centers=cp.asarray(centers_host);route_index=brute_force.build(centers,metric='sqeuclidean');order=cp.asarray(np.load(a.shared/'list_order.npy'),dtype=cp.int64);offsets=cp.asarray(np.r_[0,np.cumsum(sizes)],dtype=cp.int64);flags=cp.zeros(npages,cp.int32)
mark=cp.RawKernel('''extern "C" __global__ void mark(const long long* order,const long long* offsets,const long long* lists,int n,int* flags){int l=blockIdx.x;if(l>=n)return;long long c=lists[l];for(long long j=offsets[c]+threadIdx.x;j<offsets[c+1];j+=blockDim.x)atomicExch(flags+order[j]/2,1);}''','mark')
scanner=RawScanner(None,labels,kernel=a.kernel)
current=stat();stage=3*a.chunk_pages*4096;mapbytes=npages*4;reserve=a.reserve_mib*1024**2
cache_pages=min(npages,max(0,cap-current['current']-stage-mapbytes-reserve)//4096) if a.cache_pages<0 else a.cache_pages
store=PageStore(basepath,np.load(a.rank,mmap_mode='r'),cache_pages,chunk_pages=a.chunk_pages);scanner.store=store
pf_before=resource.getrusage(resource.RUSAGE_SELF);pf_start=time.perf_counter_ns()
pf_checksum=float(np.sum(store.base[:,0],dtype=np.float64))+float(store.base[-1,-1])
pf_after=resource.getrusage(resource.RUSAGE_SELF)
prefault=dict(method='touch first float of every logical 4KiB raw payload page in this process mapping',seconds=(time.perf_counter_ns()-pf_start)/1e9,minor_faults=pf_after.ru_minflt-pf_before.ru_minflt,major_faults=pf_after.ru_majflt-pf_before.ru_majflt,checksum=pf_checksum,scope='startup host-RAM backing preparation, not GPU cache or HBF hardware service')
def plan(dq):
 dr=cp.empty((len(dq),a.nprobe),cp.int64);rd=cp.empty_like(dr,dtype=cp.float32);brute_force.search(route_index,dq,a.nprobe,neighbors=dr,distances=rd);ul=cp.unique(dr);flags.fill(0);mark((len(ul),),(256,),(order,offsets,ul,np.int32(len(ul)),flags));pages=cp.flatnonzero(flags).get().astype(np.int64,copy=False);return dr.get(),pages
wq=cp.asarray(np.ascontiguousarray(query[:a.batch]));wr,wp=plan(wq);wt=store.begin(wp[:a.chunk_pages]);scanner.finish(wt,wq,wr);del wq,wr,wp;gc.collect()
config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};config.update(scope='Arrival-driven actual GPU FP32 scan and complete-page host-memory/H2D; not HBF or NVMe service',device_cap_bytes=cap,pinned_cap_bytes=1024**3,tf32_override=os.environ['NVIDIA_TF32_OVERRIDE'],precision='FP32 data, SGEMM/native squared L2 scoring, FP32 top10; no raw quantization',context_free=context,metadata_memory=current,reserve_bytes=reserve,store=store.meta,ready_memory=stat(),index='resident coarse centroids+labels/list map only; no resident PQ',centers_sha256=hashlib.sha256(centers_host.tobytes()).hexdigest(),labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest())
source_paths=[Path(__file__),Path(__file__).with_name('page_store_v2.py'),Path(__file__).with_name('raw_scanner.py'),Path(__file__).with_name('raw_score.cu'),Path(__file__).resolve().parents[1]/'shared'/'host_gather.py',Path(__file__).resolve().parents[1]/'shared'/'libhost_gather.so']
config['source_sha256']={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in source_paths}
config['allocator']='CuPy reuse pool backed by same RMM 8GiB limiter; cached/reserved blocks counted in RMM current/peak'
config['event_timing_scope']='CUDA event intervals include any intervening CPU launch gaps; not active GPU kernel time'
config['loaded_cuda_libraries']=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(name in line for name in ['libcublas','libcuvs','libcudart','libcusparse'])})
config['LD_LIBRARY_PATH']=os.environ.get('LD_LIBRARY_PATH','')
config['host_prefault']=prefault
(a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
summaries=[];answers=[];routes_saved=[]
with (a.out/'timeline.jsonl').open('w') as f:
 for rep in range(a.repeats):
  gc.collect();gc.disable();logs=[];usage_before=resource.getrusage(resource.RUSAGE_SELF);repbegin=time.perf_counter_ns()
  if os.environ.get('ANN_CUDA_PROFILE')=='1':cp.cuda.profiler.start()
  for lo in range(a.start,a.start+a.count,a.batch):
   hi=min(lo+a.batch,a.start+a.count);cp.cuda.nvtx.RangePush('C_QUERY_WINDOW');begin=time.perf_counter_ns();dq=cp.asarray(np.ascontiguousarray(query[lo:hi]));route_begin=time.perf_counter_ns();routes,pages=plan(dq);route_end=time.perf_counter_ns();ticket=store.begin(pages);ans,dist,m=scanner.finish(ticket,dq,routes);end=time.perf_counter_ns();cp.cuda.nvtx.RangePop()
   recall=float(np.mean([len(set(x).intersection(g[:10]))/10 for x,g in zip(ans,gt[lo:hi])]))
   legal_pairs=int(sizes[routes].sum());dense_pairs=(hi-lo)*len(pages)*2
   row=dict(rep=rep,lo=lo,hi=hi,begin_ns=begin,route_begin_ns=route_begin,route_end_ns=route_end,end_ns=end,wall_s=(end-begin)/1e9,recall_at10=recall,legal_query_vector_pairs=legal_pairs,dense_query_vector_pairs=dense_pairs,extra_dense_pairs=dense_pairs-legal_pairs,pair_execution='sgemm computes dense pairs then masks; native filter implementation may avoid pairs',memory=stat(),**m)
   logs.append(row);answers.append(ans);routes_saved.append(routes)
   del dq
  elapsed=(time.perf_counter_ns()-repbegin)/1e9
  if os.environ.get('ANN_CUDA_PROFILE')=='1':cp.cuda.profiler.stop()
  gc.enable();service=sum(x['wall_s'] for x in logs)
  summary=dict(rep=rep,loop_seconds=elapsed,service_seconds=service,service_qps=a.count/service,loop_qps=a.count/elapsed,recall_at10=sum(x['recall_at10']*(x['hi']-x['lo']) for x in logs)/a.count,actual_h2d_bytes=sum(x['transferred_bytes'] for x in logs),dense_pairs=sum(x['dense_query_vector_pairs'] for x in logs),legal_pairs=sum(x['legal_query_vector_pairs'] for x in logs),memory=stat(),latency_scope='saturated closed-loop batches; arrival/batching wait excluded')
  usage_after=resource.getrusage(resource.RUSAGE_SELF);summary['host_faults']=dict(minor=usage_after.ru_minflt-usage_before.ru_minflt,major=usage_after.ru_majflt-usage_before.ru_majflt)
  summaries.append(summary);print(json.dumps(summary),flush=True)
  f.write(''.join(json.dumps(row)+'\n' for row in logs));f.flush()
np.save(a.out/'answers.npy',np.concatenate(answers));np.save(a.out/'routes.npy',np.concatenate(routes_saved));(a.out/'summary.json').write_text(json.dumps(dict(complete=True,results=summaries,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
