"""Strong compatible native cuVS IVF-PQ resident-code baseline, same raw rerank.
Complete codes are allowed to reside if they fit the common 8GiB budget.
"""
import os
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import argparse,json,time,sys
from pathlib import Path
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=512);p.add_argument('--nprobe',type=int,default=1408);p.add_argument('--r',type=int,default=2048);p.add_argument('--mode',choices=['FUNCTIONAL','L3','P3'],default='FUNCTIONAL');p.add_argument('--repeats',type=int,default=1);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3-64*1024**2));rmm.mr.set_current_device_resource(mr);pool=cp.cuda.MemoryPool(rmm_cupy_allocator);cp.cuda.set_allocator(pool.malloc)
from engine import fbin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'));from hbf_model import HBFModel,Config
base=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');queries=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');gt=np.load(a.gt,mmap_mode='r');index=ivf_pq.load(str(a.index/'index.bin'));sp=ivf_pq.SearchParams(n_probes=a.nprobe,lut_dtype=np.float32,internal_distance_dtype=np.float32,coarse_search_dtype=np.float32,max_internal_batch_size=32)
k=cp.RawModule(code=Path(__file__).with_name('ivf_kernels.cu').read_text()).get_function('rerank');rows=[]
for rep in range(a.repeats):
 clock=0;model=HBFModel(Config(mode=('L3' if a.mode=='FUNCTIONAL' else a.mode),trace_limit=0))
 for lo in range(a.start,a.start+a.count,32):
  q=cp.asarray(np.ascontiguousarray(queries[lo:lo+32]));t=time.perf_counter_ns();st,en=cp.cuda.Event(),cp.cuda.Event();st.record();dd,ii=ivf_pq.search(sp,index,q,a.r);en.record();en.synchronize();gpu=cp.cuda.get_elapsed_time(st,en);clock+=int(gpu*1e9);candidate_known=clock;cand=cp.asnumpy(cp.asarray(ii));ans=[];ds=[];rawbytes=0
  for b,ids in enumerate(cand):
   ranges=[(int(i)*2048,2048) for i in ids];rawbytes+=len(ids)*2048
   if a.mode!='FUNCTIONAL':clock=model.read_ranges(ranges,at_ps=clock,known_at_ps=candidate_known,destination_capacity_bytes=64*1024**2,compact=True)['completed_ps']
   raw=cp.asarray(np.ascontiguousarray(base[ids]));dist=cp.empty(len(ids),'f4');ci=cp.asarray(ids);st.record();k((len(ids),),(32,),(q[b],raw,dist,np.int32(len(ids))));order=cp.argsort((dist.view(cp.uint32).astype(cp.uint64)<<np.uint64(32))|ci.astype(cp.uint32).astype(cp.uint64))[:10];ri=ci[order];rd=dist[order];en.record();en.synchronize();ms=cp.cuda.get_elapsed_time(st,en);gpu+=ms;clock+=int(ms*1e9);ans.append(ri.get());ds.append(rd.get())
  ans=np.stack(ans);rec=np.array([len(set(x)&set(y[:10]))/10 for x,y in zip(ans,gt[lo:lo+32])]);np.savez(a.out/f'answers_r{rep}_q{lo}.npz',ids=ans,distances=np.stack(ds),candidates=cand,recall=rec)
  memory=int(mr.allocation_counts.peak_bytes)+64*1024**2;assert memory<=8*1024**3
  row=dict(lo=lo,repeat=rep,recall_mean=float(rec.mean()),gpu_event_envelopes_ms=gpu,harness_wall_ms=(time.perf_counter_ns()-t)/1e6,logical_completed_ps=clock,logical_memory_peak=memory,raw_requested_bytes=rawbytes,model=model.summary() if a.mode!='FUNCTIONAL' else None,scope='Native cuVS resident-code IVF-PQ + actual GPU FP32 rerank. Same 8GiB/ready32. No external code-read dependency because complete code index fits.')
  rows.append(row);(a.out/'rows.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,queries=a.count,repeats=a.repeats,recall_mean=float(np.mean([r['recall_mean'] for r in rows]))),indent=2))
