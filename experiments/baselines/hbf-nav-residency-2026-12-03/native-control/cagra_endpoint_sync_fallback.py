"""Frozen official CAGRA endpoint. Remote only; no cache or page coalescing claim."""
import os
os.environ.setdefault('OMP_NUM_THREADS','8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
import argparse,gc,hashlib,json,resource,threading,time
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import cagra
from cuvs.common import Resources
from cagra_control import guard,monitor,mapped,quality
import socket
assert socket.gethostname().split('.')[0]=='cloudsys02'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1','Physical GPU1 must be the only visible CUDA device'
ROOT=Path('/home/kec23008/hbf-nav-residency-2026-12-03/native-control')
INDEX=ROOT/'pq128/index.bin'
B,K,R,D=128,1024,512,512
CAP=4<<30

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['validate','test']);p.add_argument('--out',required=True);p.add_argument('--validation');p.add_argument('--sync-audit');a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 identity=dict(source_sha256=source,index_bytes=INDEX.stat().st_size,index_mtime_ns=INDEX.stat().st_mtime_ns)
 if a.phase=='test':
  assert a.validation,'Passed frozen calibration validation required'
  val=json.loads(Path(a.validation).read_text());assert val.get('complete') and val['passed'] and val['identity']==identity
  assert val['queries']==[4096,4608] and val['quality']['recall']>=.965
 if a.phase=='validate':
  assert a.sync_audit
  audit=json.loads(Path(a.sync_audit).read_text());assert audit['complete'] and audit['passed'] and audit['same_candidate_refinement_equal']
  assert audit['queries']==[4096,4608] and all(z['recall']>=.965 for z in audit['qualities'])
  assert audit['index_bytes']==INDEX.stat().st_size and audit['index_mtime_ns']==INDEX.stat().st_mtime_ns
  assert audit['source_sha256']==hashlib.sha256((ROOT/'audit_cagra_sync_fallback.py').read_bytes()).hexdigest()
 guard(out);stop=threading.Event();threading.Thread(target=monitor,args=(out,stop),daemon=True).start()
 mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),CAP));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
 cp.cuda.runtime.free(0);f,total=cp.cuda.runtime.memGetInfo();context=total-f;physpeak=context
 def stat():
  nonlocal physpeak
  used=total-cp.cuda.runtime.memGetInfo()[0];physpeak=max(physpeak,used);c=mr.allocation_counts
  assert c.peak_bytes<=CAP and physpeak-context<=CAP,'4GiB budget exceeded'
  return dict(rmm_current=int(c.current_bytes),rmm_peak=int(c.peak_bytes),sampled_physical_algorithm_peak=physpeak-context,context=context,cap=CAP)
 holders=[]
 def pinned(shape,dtype):
  dt=np.dtype(dtype);buf=cp.cuda.alloc_pinned_memory(int(np.prod(shape))*dt.itemsize);holders.append(buf);return np.frombuffer(buf,dt,count=int(np.prod(shape))).reshape(shape)
 raw=mapped('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');queries=mapped('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
 t=time.perf_counter();ru0=resource.getrusage(resource.RUSAGE_SELF);checksum=float(np.sum(raw[:,0],dtype=np.float64));ru1=resource.getrusage(resource.RUSAGE_SELF)
 prefault=dict(seconds=time.perf_counter()-t,checksum=checksum,major_faults=ru1.ru_majflt-ru0.ru_majflt,minor_faults=ru1.ru_minflt-ru0.ru_minflt)
 idx=cagra.load(str(INDEX));cp.cuda.runtime.deviceSynchronize();sp=cagra.SearchParams(itopk_size=1024,search_width=1,algo='multi_cta');resources=Resources()
 hq=pinned((B,D),'f4');hv=pinned((B*R,D),'f4');hi=pinned((B,R),'u4');ho=pinned((B,10),'u4');hd=pinned((B,10),'f4')
 dq=cp.empty((B,D),'f4');dx=cp.empty((B*R,D),'f4');scores=cp.empty((B,R),'f4')
 score=cp.RawKernel(r'''extern "C" __global__ void score(const float*x,const float*q,float*out,int n,int R){int w=(blockIdx.x*256+threadIdx.x)/32,l=threadIdx.x%32;if(w>=n)return;float s=0;for(int d=l;d<512;d+=32){float v=x[(long long)w*512+d]-q[(long long)(w/R)*512+d];s=fmaf(v,v,s);}for(int z=16;z;z/=2)s+=__shfl_down_sync(0xffffffff,s,z);if(l==0)out[w]=s;}''','score')
 def batch(lo,events=False):
  marks={};ts=time.perf_counter_ns()
  def run(name,fn):
   if not events:return fn()
   e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record();ret=fn();e1.record();marks[name]=(e0,e1);return ret
  np.copyto(hq,queries[lo:lo+B]);run('query_h2d',lambda:dq.set(hq))
  cp.cuda.get_current_stream().synchronize() # Input ready before resource-stream dispatch.
  search_start=time.perf_counter_ns();dd,ii=cagra.search(sp,idx,dq,K,resources=resources);resources.sync();search_ready_ns=time.perf_counter_ns()-search_start
  dd=cp.asarray(dd);ii=cp.asarray(ii)
  sentinel=(ii==cp.uint32(0xffffffff));valid=ii<len(raw)
  assert bool(cp.all(cp.isfinite(dd)).item()),'Nonfinite search distance'
  assert bool(cp.all(valid | (sentinel & (dd==cp.float32(np.finfo('f4').max)))).item()),'Invalid ID or malformed sentinel'
  assert bool(cp.all(cp.sum(valid,axis=1)>=R).item()),'Fewer than512 valid candidates'
  def candidate_order():
   # Installed CuPy lexsort lacks batched axes. Pack finite float total order + ID.
   bits=(dd+cp.float32(0)).view(cp.uint32)
   ordered=cp.where((bits & cp.uint32(0x80000000))!=0,~bits,bits ^ cp.uint32(0x80000000))
   keys=(ordered.astype(cp.uint64)<<cp.uint64(32)) | ii.astype(cp.uint64)
   keys=cp.where(sentinel,cp.uint64(0xffffffffffffffff),keys)
   return cp.argsort(keys,axis=1)
  perm=run('candidate_order',candidate_order);di=run('prefix_gather',lambda:cp.take_along_axis(ii,perm[:,:R],axis=1))
  di.get(out=hi);idsready=time.perf_counter_ns()
  if a.phase=='validate':
   cpu_dd=dd.get();cpu_ii=ii.get();gpu_order=perm.get()
   assert all(len(np.unique(row[row<len(raw)]))==int(np.sum(row<len(raw))) for row in cpu_ii),'Duplicate valid candidate IDs'
   cpu_key=np.where(cpu_ii==np.uint32(0xffffffff),np.inf,cpu_dd)
   cpu_order=np.lexsort((cpu_ii,cpu_key),axis=1)
   expected=np.take_along_axis(cpu_ii,cpu_order,axis=1)
   actual=np.take_along_axis(cpu_ii,gpu_order,axis=1)
   assert np.array_equal(expected,actual),'Full1024 GPU sort differs from CPU lexsort'
   assert np.array_equal(hi,expected[:,:R]),'Prefix512 differs from CPU lexsort'
  # mode=clip avoids np.take's default raise-mode output buffering; candidates checked below.
  assert np.all(hi<len(raw)) and all(len(np.unique(row))==R for row in hi),'Invalid or duplicate prefix512'
  ft=time.perf_counter_ns();np.take(raw,hi.reshape(-1),axis=0,out=hv,mode='clip');gather_ns=time.perf_counter_ns()-ft
  run('raw_h2d',lambda:dx.set(hv));run('distance',lambda:score(((B*R+7)//8,),(256,),(dx,dq,scores,B*R,R)))
  order=run('topk',lambda:cp.argsort(scores,axis=1)[:,:10]);ans=run('answer_gather',lambda:cp.take_along_axis(di,order,axis=1));ds=cp.take_along_axis(scores,order,axis=1)
  ans.get(out=ho);ds.get(out=hd);cp.cuda.get_current_stream().synchronize();end=time.perf_counter_ns()
  assert np.isfinite(hd).all() and np.all(ho<len(raw)),'Invalid final answer'
  assert all(len(np.unique(row))==10 for row in ho),'Duplicate answer IDs'
  m=dict(begin=lo,search_dispatch_to_resource_sync_ns=search_ready_ns,service_ns=end-ts,candidate_ready_ns=idsready-ts,host_gather_ns=gather_ns,raw_h2d_bytes=hv.nbytes)
  if events:m['gpu_ms']={k:float(cp.cuda.get_elapsed_time(*v)) for k,v in marks.items()}
  stat();return ho.copy(),hd.copy(),hi.copy(),m
 # Only calibration queries for warmup; no timing uses test warmup.
 batch(4096);batch(4096,True);gc.collect()
 config=dict(identity=identity,phase=a.phase,prefault=prefault,batch=B,search_k=K,refine_R=R,pinned_bytes=sum(x.nbytes for x in [hq,hv,hi,ho,hd]),ready_memory=stat(),scope='Actual host-RAM/PCIe endpoint; no HBF latency measurement',limitations=['Search timing is CPU dispatch through resource.sync, not GPU event time','Bidirectional synchronization adds overhead; safe baseline, not overlap-optimal','No raw-vector GPU cache','No page coalescing; duplicate candidate vectors transferred','GPU exact top-k uses CuPy argsort; not claimed globally strongest','RMM allocator peak is hard-capped; physical usage is sampled, so non-RMM transient peaks are not exhaustively tracked'],calibration_semantics='search1024 -> sort approximate distance and ID -> prefix512 -> exact FP32 L2 -> top10')
 (out/'config.json').write_text(json.dumps(config,indent=2))
 start,count=(4096,512) if a.phase=='validate' else (4608,4096)
 gt=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy') if a.phase=='validate' else np.load(ROOT/'exact_l2_ids_8704.npy')
 rows=[];ref=None
 for rep in range(3):
  ans=[];dist=[];candidates=[];timeline=[];t=time.perf_counter_ns()
  for lo in range(start,start+count,B):
   aa,dd,cc,mm=batch(lo);ans.append(aa);dist.append(dd);candidates.append(cc);timeline.append(mm)
  wall=time.perf_counter_ns()-t;ans=np.concatenate(ans);dist=np.concatenate(dist);candidates=np.concatenate(candidates)
  if ref is None:ref=ans.copy()
  # Native search may vary across repeats; retain every answer and quality.
  for name,arr in [('ids',ans),('dist',dist),('candidates',candidates)]:np.save(out/f'rep{rep}.{name}.npy',arr)
  row=dict(rep=rep,quality=quality(ans,gt[start:start+count]),service_ns=sum(z['service_ns'] for z in timeline),loop_ns=wall,memory=stat())
  if a.phase=='test':
   thresholds=np.load(ROOT/'test_gt_fp64_distance10.npy');valid=[]
   for j in range(count):
    delta=raw[ans[j]].astype('f8')-queries[start+j].astype('f8');exact=np.sum(delta*delta,axis=1);valid.append(float(np.mean(exact<=thresholds[j])))
   row['tie_aware_distance_valid_fraction']=float(np.mean(valid));row['strict_recall_pass']=row['quality']['recall']>=.96
  rows.append(row);(out/'summary.json').write_text(json.dumps(rows,indent=2));(out/f'rep{rep}.timeline.json').write_text(json.dumps(timeline))
 if a.phase=='validate':
  assert all(row['quality']['recall']>=.965 for row in rows),'A calibration repeat fell below .965'
 # Independent event pass, excluded from primary endpoint latency.
 diagnostics=[]
 for lo in range(start,start+count,B):
  aa,dd,cc,mm=batch(lo,True);diagnostics.append(mm)
 assert len(diagnostics)==count//B
 for m in diagnostics:
  assert all(np.isfinite(v) and v>=0 for v in m['gpu_ms'].values())
  assert all(m['gpu_ms'][k]>0 for k in ['candidate_order','raw_h2d','distance','topk'])
 (out/'events.json').write_text(json.dumps(diagnostics,indent=2))
 if a.phase=='validate':
  gate=dict(complete=True,passed=True,identity=identity,queries=[4096,4608],quality=min((z['quality'] for z in rows),key=lambda x:x['recall']),all_repeat_qualities=[z['quality'] for z in rows],synchronization='input stream synchronize, then resource.sync before consumption',full1024_sort_and_prefix512_exact=True,event_diagnostics_passed=True)
  tmp=out/'validation.json.tmp';tmp.write_text(json.dumps(gate,indent=2));tmp.replace(out/'validation.json')
 stop.set();print(json.dumps(rows),flush=True)
if __name__=='__main__':main()
