"""Native resident CAGRA VPQ + real bounded 4KiB supply + GPU final refinement.
Queries arrive in windows of 128. No query from a future window is visible.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
import argparse,json,time,gc,hashlib,sys,resource
from pathlib import Path
import numpy as np,cupy as cp,rmm
from cuvs.neighbors import cagra
from rmm.allocators.cupy import rmm_cupy_allocator
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'c'))
from page_store_v2 import PageStore
from cagra_candidates import fbin,quality

def main():
    p=argparse.ArgumentParser();p.add_argument('--index',required=True);p.add_argument('--selected',required=True);p.add_argument('--candidate-root',required=True);p.add_argument('--out',required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=512);p.add_argument('--repeats',type=int,default=3);p.add_argument('--cache',choices=['trained','none'],default='trained');p.add_argument('--refine',choices=['native','fused'],default='native');p.add_argument('--visible-bytes-per-second',type=float,default=0);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    cap=8*1024**3;mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),cap));rmm.mr.set_current_device_resource(mr)
    pool=cp.cuda.MemoryPool(rmm_cupy_allocator);cp.cuda.set_allocator(pool.malloc)
    cp.cuda.runtime.free(0);initial_free,total=cp.cuda.runtime.memGetInfo()
    def stat():
        c=mr.allocation_counts
        return dict(current=int(c.current_bytes),peak=int(c.peak_bytes),physical_used=int(total-cp.cuda.runtime.memGetInfo()[0]),initial_context=int(total-initial_free),cupy_pool_reserved=pool.total_bytes(),cupy_pool_live=pool.used_bytes())
    idx=cagra.load(a.index);sel=json.loads(Path(a.selected).read_text());assert sel['qualified']
    cfg=sel['config'];R=sel['R'];B=cfg['batch'];assert B==128 and a.count%B==0
    sp=cagra.SearchParams(**{k:v for k,v in cfg.items() if k!='batch'})
    rawpath='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin';query=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');gt=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')
    # Exact query/kernel shape warmup uses only tuning queries.
    dq=cp.asarray(np.ascontiguousarray(query[:B]));dd,di=cagra.search(sp,idx,dq,R);cp.cuda.runtime.deviceSynchronize();warm_ids=cp.asnumpy(di).astype(np.int64);warm_query=dq
    warm_stats=stat();workspace=max(0,warm_stats['peak']-warm_stats['current'])
    n=10004480;npages=n//2;budget_cache=max(0,cap-warm_stats['current']-3*16384*4096-npages*4-max(128*1024**2,workspace+B*R*512*4*2))
    cache_pages=budget_cache//4096 if a.cache=='trained' else 0
    rank_training_count=256 if a.start<512 else 512
    cand=np.load(Path(a.candidate_root)/sel['candidate_file'])[:rank_training_count,:R]
    counts=np.bincount((cand//2).ravel(),minlength=npages);hot=np.flatnonzero(counts);hot=hot[np.lexsort((hot,-counts[hot]))]
    rng=np.random.default_rng(20261124);tail=rng.permutation(npages);tail=tail[counts[tail]==0];rank=np.concatenate([hot,tail]).astype(np.int64)
    store=PageStore(rawpath,rank,cache_pages)
    if a.visible_bytes_per_second:
        from rate_limited_store import VisibleRateStore
        store=VisibleRateStore(store,a.visible_bytes_per_second)
    ru0=resource.getrusage(resource.RUSAGE_SELF);pf0=time.perf_counter()
    # Establish the SAME host-RAM backing state for GPU-cache/no-cache arms.
    # This neither transfers raw pages to GPU nor changes any query page demand.
    prefault_checksum=float(np.sum(store.base[:,0],dtype=np.float64))
    ru1=resource.getrusage(resource.RUSAGE_SELF)
    host_prefault=dict(seconds=time.perf_counter()-pf0,checksum=prefault_checksum,minor_faults=ru1.ru_minflt-ru0.ru_minflt,major_faults=ru1.ru_majflt-ru0.ru_majflt,kind='read one float per 4KiB host backing page; outside steady-state serving')
    ticket=store.begin(np.unique(warm_ids//2));store.finish(ticket,warm_ids,warm_query,refine_mode=a.refine)
    del warm_query,dq,dd,di,warm_ids;gc.collect()
    libs=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/' in line and any(s in line for s in ['libcuda','libcuvs','libcublas','libnvrtc','libhost_gather'])})
    config=dict(args=vars(a),selected=sel,resource_cap=cap,ready_window=B,index_stat=dict(bytes=Path(a.index).stat().st_size,mtime_ns=Path(a.index).stat().st_mtime_ns),warm_stats=warm_stats,cache=store.meta,rank_training_queries=[0,rank_training_count],ready_stats=stat(),query_release='next 128-query window after previous result completion',evidence='actual GPU and host-memory/PCIe endpoint; not HBF or NVMe',loaded_libraries=libs,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n');rows=[]
    config['host_prefault']=host_prefault
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    with (out/'timeline.jsonl').open('w') as timeline:
      for rep in range(a.repeats):
        gc.collect();gc.disable();trace_rows=[]
        if os.environ.get('ANN_CUDA_PROFILE')=='1':cp.cuda.profiler.start()
        cp.cuda.nvtx.RangePush('ANN_TIMED')
        answers=[];distances=[];candidates=[];service_ns=0;pass_ru0=resource.getrusage(resource.RUSAGE_SELF);row_start=time.perf_counter_ns();count_bytes=0;search_stream_ms=0.;refine_stream_ms=0.;copy_stream_ms=0.
        for lo in range(a.start,a.start+a.count,B):
            t0=time.perf_counter_ns();dq=cp.asarray(np.ascontiguousarray(query[lo:lo+B]));e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record();dd,di=cagra.search(sp,idx,dq,R);e1.record();ids=cp.asnumpy(di).astype(np.int64);e1.synchronize();candidate_ready=time.perf_counter_ns()
            ticket=store.begin(np.unique(ids//2));answer,distance,metrics=store.finish(ticket,ids,dq,refine_mode=a.refine);end=time.perf_counter_ns()
            measured=end-t0;service_ns+=measured;count_bytes+=metrics['transferred_bytes'];sms=cp.cuda.get_elapsed_time(e0,e1);search_stream_ms+=sms;refine_stream_ms+=metrics['refine_event_ms'];copy_stream_ms+=metrics['copy_event_ms']
            record={**metrics,**dict(rep=rep,query_begin=lo,query_count=B,window_begin_ns=t0,candidates_ready_ns=candidate_ready,completed_ns=end,service_ns=measured,candidate_stream_elapsed_ms=sms)}
            trace_rows.append(record);answers.append(answer);distances.append(distance);candidates.append(ids)
            del dq,dd,di
        wall_ns=time.perf_counter_ns()-row_start;pass_ru1=resource.getrusage(resource.RUSAGE_SELF);cp.cuda.nvtx.RangePop();gc.enable()
        if os.environ.get('ANN_CUDA_PROFILE')=='1':cp.cuda.profiler.stop()
        timeline.writelines(json.dumps(record)+'\n' for record in trace_rows);timeline.flush()
        ans=np.concatenate(answers);ds=np.concatenate(distances);cc=np.concatenate(candidates)
        np.save(out/f'rep{rep}.ids.npy',ans);np.save(out/f'rep{rep}.dist.npy',ds);np.save(out/f'rep{rep}.candidates.npy',cc)
        row=dict(rep=rep,queries=a.count,quality=quality(ans,gt[a.start:a.start+a.count,:10]),service_seconds=service_ns/1e9,loop_seconds=wall_ns/1e9,service_qps=a.count/(service_ns/1e9),loop_qps=a.count/(wall_ns/1e9),actual_outer_bytes=count_bytes,candidate_stream_elapsed_ms=search_stream_ms,refine_stream_elapsed_ms=refine_stream_ms,copy_stream_elapsed_ms=copy_stream_ms,memory=stat())
        row['minor_faults']=pass_ru1.ru_minflt-pass_ru0.ru_minflt;row['major_faults']=pass_ru1.ru_majflt-pass_ru0.ru_majflt
        rows.append(row);(out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
if __name__=='__main__':main()
