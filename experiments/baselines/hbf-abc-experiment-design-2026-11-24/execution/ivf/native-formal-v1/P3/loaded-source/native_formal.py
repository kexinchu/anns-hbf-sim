"""Strong compatible native cuVS IVF-PQ resident-code baseline, same raw rerank.
Complete codes are allowed to reside if they fit the common 8GiB budget.
"""
import os
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import argparse,json,time,sys,gzip
from pathlib import Path
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=512);p.add_argument('--nprobe',type=int,default=1408);p.add_argument('--r',type=int,default=2048);p.add_argument('--mode',choices=['FUNCTIONAL','L3','P3'],default='FUNCTIONAL');p.add_argument('--repeats',type=int,default=1);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3-64*1024**2));rmm.mr.set_current_device_resource(mr);pool=cp.cuda.MemoryPool(rmm_cupy_allocator);cp.cuda.set_allocator(pool.malloc)
import hashlib,shutil
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for z in iter(lambda:f.read(8*1024**2),b''):h.update(z)
 return h.hexdigest()
from engine import fbin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'));from hbf_model import HBFModel,Config
base=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');queries=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');gt=np.load(a.gt,mmap_mode='r');index=ivf_pq.load(str(a.index/'index.bin'));sp=ivf_pq.SearchParams(n_probes=a.nprobe,lut_dtype=np.float32,internal_distance_dtype=np.float32,coarse_search_dtype=np.float32,max_internal_batch_size=32)
# Train-only warmup; index remains resident, model created only below.
wq=cp.asarray(np.ascontiguousarray(queries[:32]));wd,wi=ivf_pq.search(sp,index,wq,a.r);cp.cuda.get_current_stream().synchronize();del wq,wd,wi
(a.out/'loaded-source').mkdir();shutil.copy2(__file__,a.out/'loaded-source'/Path(__file__).name);shutil.copy2(Path(__file__).with_name('ivf_kernels.cu'),a.out/'loaded-source'/'ivf_kernels.cu')
(a.out/'config.json').write_text(json.dumps(dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},source_sha256=digest(__file__),helper_sha256=digest(Path(__file__).with_name('engine.py')),kernel_sha256=digest(Path(__file__).with_name('ivf_kernels.cu')),model_sha256=digest(Path(__file__).resolve().parents[1]/'model'/'hbf_model.py'),index_sha256=digest(a.index/'index.bin'),gt_sha256=digest(a.gt),query_sha256=hashlib.sha256(np.asarray(queries[a.start:a.start+a.count]).tobytes()).hexdigest(),warmup='tune0:32 native search plus tune0 raw rerank initialization below, excluded; resident index retained',scope='Native cuVS resident codes, serial query raw rerank conditional model. H2D/D2H simulator transport excluded from logical clock. Event envelopes not kernel-only.'),indent=2))
k=cp.RawModule(code=Path(__file__).with_name('ivf_kernels.cu').read_text()).get_function('rerank');rows=[]
def refine(q,raw,dist,ci):
 k((len(ci),),(32,),(q,raw,dist,np.int32(len(ci))));order=cp.argsort((dist.view(cp.uint32).astype(cp.uint64)<<np.uint64(32))|ci.astype(cp.uint32).astype(cp.uint64))[:10];return ci[order],dist[order]
# Same helper, dtype, size, keys and gather as measurement; only tune q0.
wr=cp.asarray(np.ascontiguousarray(base[:a.r]));wq=cp.asarray(np.ascontiguousarray(queries[0]));wv=cp.empty(a.r,'f4');wi=cp.arange(a.r,dtype='i8');wa,wd=refine(wq,wr,wv,wi);wa.get();wd.get();cp.cuda.get_current_stream().synchronize();del wr,wq,wv,wi,wa,wd
for name,path in [('hbf_model.py',Path(__file__).resolve().parents[1]/'model'/'hbf_model.py'),('engine.py',Path(__file__).with_name('engine.py'))]:shutil.copy2(path,a.out/'loaded-source'/name)
for rep in range(a.repeats):
 clock=0;model=HBFModel(Config(mode=('L3' if a.mode=='FUNCTIONAL' else a.mode),trace_limit=0))
 for lo in range(a.start,a.start+a.count,32):
  trace=gzip.open(a.out/f'trace_r{rep}_q{lo}.jsonl.gz','wt',compresslevel=1) if rep==0 and lo==a.start else None;model.trace_sink=(lambda row:trace.write(json.dumps(row)+'\n')) if trace else None;read_phases=[];window_start=clock;t=time.perf_counter_ns();transport=0.;feedback=0.;ts,te=cp.cuda.Event(),cp.cuda.Event();ts.record();q=cp.asarray(np.ascontiguousarray(queries[lo:lo+32]));te.record();te.synchronize();transport+=cp.cuda.get_elapsed_time(ts,te);st,en=cp.cuda.Event(),cp.cuda.Event();st.record();dd,ii=ivf_pq.search(sp,index,q,a.r);en.record();en.synchronize();gpu=cp.cuda.get_elapsed_time(st,en);clock+=int(gpu*1e9);candidate_known=clock;ts.record();cand=cp.asnumpy(cp.asarray(ii));te.record();te.synchronize();feedback+=cp.cuda.get_elapsed_time(ts,te);ans=[];ds=[];rawbytes=0
  for b,ids in enumerate(cand):
   ranges=[(int(i)*2048,2048) for i in ids];rawbytes+=len(ids)*2048
   if a.mode!='FUNCTIONAL':
    admitted=clock;barrier=model.read_ranges(ranges,at_ps=clock,known_at_ps=candidate_known,destination_capacity_bytes=64*1024**2,compact=True);clock=barrier['completed_ps'];read_phases.append(dict(query=lo+b,potential_address_known_ps=candidate_known,submitted_ps=admitted,completed_ps=clock,range_count=len(ranges),range_sha256=hashlib.sha256(np.asarray(ranges,dtype=np.int64).tobytes()).hexdigest(),delivery_bytes=barrier['delivery_bytes']))
   ts.record();raw=cp.asarray(np.ascontiguousarray(base[ids]));dist=cp.empty(len(ids),'f4');ci=cp.asarray(ii)[b];te.record();te.synchronize();transport+=cp.cuda.get_elapsed_time(ts,te);st.record();ri,rd=refine(q[b],raw,dist,ci);en.record();en.synchronize();ms=cp.cuda.get_elapsed_time(st,en);gpu+=ms;clock+=int(ms*1e9);ts.record();ans.append(ri.get());ds.append(rd.get());te.record();te.synchronize();feedback+=cp.cuda.get_elapsed_time(ts,te)
  if trace:trace.close();model.trace_sink=None
  ans=np.stack(ans);assert np.isfinite(np.stack(ds)).all();assert ((ans>=0)&(ans<len(base))).all();assert all(len(set(row))==10 for row in ans);rec=np.array([len(set(x)&set(y[:10]))/10 for x,y in zip(ans,gt[lo:lo+32])]);np.savez(a.out/f'answers_r{rep}_q{lo}.npz',ids=ans,distances=np.stack(ds),candidates=cand,recall=rec)
  memory=int(mr.allocation_counts.peak_bytes)+64*1024**2;assert memory<=8*1024**3
  row=dict(read_phases=read_phases,lo=lo,repeat=rep,recall_mean=float(rec.mean()),gpu_event_envelopes_ms=gpu,harness_wall_ms=(time.perf_counter_ns()-t)/1e6,logical_completed_ps=clock,logical_window_ps=clock-window_start,functional_h2d_gpu_event_ms=transport,feedback_transport_gpu_event_ms=feedback,logical_memory_peak=memory,raw_requested_bytes=rawbytes,model=model.summary() if a.mode!='FUNCTIONAL' else None,scope='Native cuVS resident-code IVF-PQ + actual GPU FP32 rerank. Same 8GiB/ready32. No external code-read dependency because complete code index fits.')
  rows.append(row);(a.out/'rows.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,queries=a.count,repeats=a.repeats,recall_mean=float(np.mean([r['recall_mean'] for r in rows]))),indent=2))
