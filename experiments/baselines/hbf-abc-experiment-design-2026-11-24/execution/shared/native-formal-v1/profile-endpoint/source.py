"""Native resident CAGRA + causal cold full-page rerank, real GPU/model split."""
import os
os.environ.setdefault('OMP_NUM_THREADS','8');os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
import argparse,gc,gzip,hashlib,json,struct,sys,time
from pathlib import Path
import numpy as np

def fbin(p):
    with open(p,'rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(p,dtype='<f4',mode='r',offset=8,shape=(n,d))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(16<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=int,default=4608);p.add_argument('--count',type=int,default=4096)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--mode',choices=['L3','P3'],default='P3');p.add_argument('--r',type=int,default=64)
    p.add_argument('--itopk',type=int,default=512);p.add_argument('--width',type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    import cupy as cp,rmm
    from rmm.allocators.cupy import rmm_cupy_allocator
    from cuvs.neighbors import cagra
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'))
    from hbf_model import HBFModel,Config
    cap=8*1024**3
    mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),cap))
    rmm.mr.set_current_device_resource(mr);pool=cp.cuda.MemoryPool(rmm_cupy_allocator);cp.cuda.set_allocator(pool.malloc)
    root=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24')
    idxpath=root/'shared/cagra-native-vpq256/index.bin';idx=cagra.load(str(idxpath))
    sp=cagra.SearchParams(itopk_size=a.itopk,search_width=a.width,algo='multi_cta')
    raw=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');q=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
    gt_dir=Path(__file__).parent/'gt-v3'
    assert json.loads((gt_dir/'validation.json').read_text())['pass']
    gt=np.load(gt_dir/'exact_l2_ids.npy');assert a.start+a.count<=len(gt)
    module=cp.RawModule(code=(root/'c/fine.cu').read_text(),options=('--std=c++17',))
    top=module.get_function('fine_top10');staging=cp.empty(64*1024**2,cp.uint8)
    def timed(fn,label='GPU_STAGE'):
        cp.cuda.nvtx.RangePush(label)
        st,en=cp.cuda.Event(),cp.cuda.Event();t=time.perf_counter_ns();st.record();res=fn();en.record();en.synchronize()
        result=res,cp.cuda.get_elapsed_time(st,en),time.perf_counter_ns()-t
        cp.cuda.nvtx.RangePop();return result
    def search(dq):
        dd,ii=cagra.search(sp,idx,dq,a.r);ii=cp.asarray(ii)
        pages,inverse=cp.unique((ii.astype(cp.int64)//2).ravel(),return_inverse=True)
        return ii.astype(cp.int64),pages,inverse
    def refine(dq,ids,pages,inverse):
        fine=pages.reshape(-1,2,512)[inverse,ids.ravel()%2].reshape(-1,512)
        dist=cp.empty(ids.shape,cp.float32);out=cp.empty((len(dq),10),cp.int64);od=cp.empty((len(dq),10),cp.float32)
        top((len(dq),),(256,),(fine,dq,ids,dist,out,od,np.int32(a.r),np.int32(512)),shared_mem=a.r*4)
        return out,od
    # Compile/search/refine on tune only, then discard buffers and clear media state.
    wq=cp.asarray(np.ascontiguousarray(q[:a.batch]));(wi,wp,winv),_,_=timed(lambda:search(wq))
    wh=wp.get();wd=cp.asarray(np.asarray(raw).reshape(-1,1024)[wh]);timed(lambda:refine(wq,wi,wd,winv))
    del wq,wi,wp,winv,wh,wd;gc.collect();pool.free_all_blocks()
    cfg=Config(mode=a.mode,trace_limit=0)
    config=dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},budget_bytes=cap,ready_queries=a.batch,index_resident=True,raw_cache='none',physical_gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),model=HBFModel(cfg).summary(),scope='native GPU measurement plus uncalibrated causal HBF model; serial search/read/refine reference',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),index_file_bytes=idxpath.stat().st_size,limitations=['CUDA-event envelopes are not SM utilization','Python request submission and functional H2D are harness costs','target-native control cost not calibrated; model is GPU-event plus media reference'])
    config['sha256']={str(p):sha(p) for p in [Path(__file__),Path(__file__).resolve().parents[1]/'model/hbf_model.py',root/'c/fine.cu',idxpath,gt_dir/'exact_l2_ids.npy']}
    config['input_validation']=json.loads((gt_dir/'validation.json').read_text())
    (a.out/'source.py').write_text(Path(__file__).read_text())
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n');results=[]
    with (a.out/'timeline.jsonl').open('w') as log:
      for rep in range(a.repeats):
        trace=gzip.open(a.out/f'rep{rep}.first-window.events.jsonl.gz','wt')
        model=HBFModel(cfg,trace_sink=lambda row:trace.write(json.dumps(row)+'\n'));answers=[];distances=[];candidate=[];sums=dict(search_ms=0.,refine_ms=0.,functional_copy_ms=0.,harness_phase_ns=0)
        if os.environ.get('ANN_CUDA_PROFILE')=='1':cp.cuda.profiler.start()
        begin=time.perf_counter()
        for lo in range(a.start,a.start+a.count,a.batch):
            dq=cp.asarray(np.ascontiguousarray(q[lo:min(a.start+a.count,lo+a.batch)]));cp.cuda.get_current_stream().synchronize()
            (ids,pages,inv),sms,sns=timed(lambda:search(dq),'NATIVE_SEARCH')
            model.advance_to(model.now_ps+int(round(sms*1e9)))
            hostpages=pages.get();ranges=[(int(v)*4096,4096) for v in hostpages]
            known=model.now_ps;read=model.read_ranges(ranges,at_ps=known,known_at_ps=known,destination_capacity_bytes=64*1024**2,compact=True)
            # Only completed payload is fetched from the functional host backing.
            t=time.perf_counter_ns();hp=np.asarray(raw).reshape(-1,1024)[hostpages]
            db,copyms,copyns=timed(lambda:cp.asarray(hp),'FUNCTIONAL_H2D')
            (ans,ds),rms,rns=timed(lambda:refine(dq,ids,db,inv),'NATIVE_REFINE')
            model.advance_to(model.now_ps+int(round(rms*1e9)))
            answers.append(ans.get());distances.append(ds.get());candidate.append(ids.get())
            row=dict(rep=rep,query_begin=lo,query_count=len(dq),address_known_ps=known,read_completed_ps=read['completed_ps'],completed_ps=model.now_ps,search_gpu_ms=sms,refine_gpu_ms=rms,functional_copy_ms=copyms,host_materialize_and_gpu_ns=time.perf_counter_ns()-t,read_counters=read['counters'],address_sha256=hashlib.sha256(hostpages.tobytes()).hexdigest())
            row['gpu_peak_allocated_bytes']=int(mr.allocation_counts.peak_bytes)
            row['gpu_current_allocated_bytes']=int(mr.allocation_counts.current_bytes)
            row['pool_reserved_bytes']=pool.total_bytes()
            log.write(json.dumps(row)+'\n');log.flush()
            if lo==a.start:trace.close();model.trace_sink=None
            sums['search_ms']+=sms;sums['refine_ms']+=rms;sums['functional_copy_ms']+=copyms;sums['harness_phase_ns']+=sns+copyns+rns
            del dq,ids,pages,inv,db,ans,ds,hp,read
            # Native path has no later request-ID dependencies; retain bank state/counters.
            model.requests.clear()
        ids=np.concatenate(answers);dd=np.concatenate(distances);cc=np.concatenate(candidate)
        assert np.isfinite(dd).all() and np.all((ids>=0)&(ids<len(raw)))
        assert all(len(set(x))==10 for x in ids)
        np.save(a.out/f'rep{rep}.ids.npy',ids);np.save(a.out/f'rep{rep}.dist.npy',dd);np.save(a.out/f'rep{rep}.candidates.npy',cc)
        rr=np.array([len(set(x)&set(y))/10 for x,y in zip(ids,gt[a.start:a.start+a.count])])
        np.save(a.out/f'rep{rep}.recall.npy',rr)
        counts=mr.allocation_counts
        res=dict(rep=rep,queries=a.count,recall=float(rr.mean()),recall_standard_error=float(rr.std(ddof=1)/np.sqrt(len(rr))),gpu_measured=sums,harness_wall_seconds=time.perf_counter()-begin,modeled_seconds=model.now_ps/1e12,modeled_qps=a.count/(model.now_ps/1e12),model=model.summary(),allocation_peak_bytes=int(counts.peak_bytes),pool_reserved_bytes=pool.total_bytes())
        assert res['allocation_peak_bytes']<=cap
        if os.environ.get('ANN_CUDA_PROFILE')=='1':cp.cuda.profiler.stop()
        results.append(res);(a.out/'summary.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(res),flush=True)
    del staging

if __name__=='__main__':main()
