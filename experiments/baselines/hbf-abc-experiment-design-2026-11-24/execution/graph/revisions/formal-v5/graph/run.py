"""Bounded-window closed-loop graph correctness/timing harness.

All ready queries reach their next legal read before the window read barrier.
GPU phases use one actual CUDA stream; reads and GPU phases do not overlap in
this reference. Read admission is intentionally conservative and reported.
"""
import argparse,hashlib,json,sys,time,os,gzip,io
from pathlib import Path
import numpy as np
from assets import Assets,build_router
from engine import Engine
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'))
from hbf_model import Config,HBFModel


def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def union_read_bound(assets,jobs):
    """Same-barrier legal union, not an implemented shared-GPU-payload result."""
    intervals=[];objects=0
    for kind in ('raw','codes','adj'):
        members=[r.ids for _,r,_ in jobs if r.kind==kind]
        if not members:continue
        ids=np.unique(np.concatenate(members));objects+=len(ids)
        for address,length in assets.ranges(kind,ids):
            intervals.append((address//64*64,((address+length+63)//64)*64))
    intervals.sort();wire=0;end=-1
    for lo,hi in intervals:
        wire+=max(0,hi-max(lo,end));end=max(end,hi)
    return dict(union_objects=objects,union_64B_delivery_lower_bound=wire,
        scope='legal same-barrier dedup lower bound; excludes GPU shared-payload gather cost; not measured optimization')


def run_window(engine,queries,organization,models,query_ids,log,cap_bytes):
    generators=[engine.query(q,organization) for q in queries]
    active=list(range(len(generators)));pending={};results={};phase_times={m:{} for m in models}
    stats=[dict(reads=0,payload_bytes=0,rounds=0,cache_hits=0,miss_objects_before_union=0) for q in queries]
    gpu_total=0;transfer_begin=len(engine.transfers);feedback_begin=len(engine.feedback_transfers);wall=time.perf_counter()
    union_total=0;physical_total=0;destination_charge=0;peak_budget=0
    profiling=engine.backend=='gpu' and os.environ.get('ANN_CUDA_PROFILE')=='1' and not getattr(engine,'profile_done',False)
    if profiling:
        from cupy.cuda import profiler
        profiler.start();engine.profile_done=True

    def commit(start,qid=None):
        nonlocal gpu_total,peak_budget
        for number,phase in enumerate(engine.phases[start:],start+1):
            dt=int(round((phase['gpu_ms'] or 0)*1e9));gpu_total+=phase['gpu_ms'] or 0
            for name,model in models.items():
                model.advance_to(model.now_ps+dt);phase_times[name][number]=model.now_ps
            log.write(json.dumps(dict(type='gpu_phase',query=None if qid is None else int(query_ids[qid]),phase_id=number,**phase))+'\n')
        if engine.backend=='gpu':
            # RMM counts actual resident payload, metadata, temporary workspaces,
            # and cached allocator blocks. The in-flight destination is additional.
            budget=engine.memory_usage()+engine.a.position.nbytes+destination_charge+64*1024**2
            peak_budget=max(peak_budget,budget)
            if budget>cap_bytes:raise MemoryError(f'HBM budget exceeded: {budget}>{cap_bytes}')

    def advance(qid,payload=None,first=False):
        start=len(engine.phases)
        try:r=next(generators[qid]) if first else generators[qid].send(payload)
        except StopIteration as done:r=None;results[qid]=done.value
        commit(start,qid);return r

    if organization=='A' and engine.native_router is not None:
        start=len(engine.phases);engine.route_window(queries);commit(start)
    for qid in active:pending[qid]=advance(qid,first=True)
    while active:
        jobs=[];components={};missing={};known={}
        for qid in active:
            r=pending[qid]
            if r is None:continue
            kinds=('codes','adj') if r.kind=='region' else (r.kind,)
            ranges=engine.a.ranges(r.kind,r.ids);jobs.append((qid,r,ranges))
            for kind in kinds:
                di=engine.upload(r.ids.astype(np.int64))
                if kind in engine.payload_cache:
                    start=len(engine.phases)
                    with engine.phase('payload_cache_lookup'):
                        valid=engine.cache_valid[kind][di]
                    commit(start,qid)
                    hit=engine.host(valid).astype(bool)
                    stats[qid]['cache_hits']+=int(hit.sum())
                    miss=r.ids[~hit]
                    miss_dep=len(engine.phases)
                else:miss=r.ids;miss_dep=r.dependency
                components[(qid,kind)]=di
                stats[qid]['miss_objects_before_union']+=len(miss)
                if len(miss):
                    missing.setdefault(kind,[]).append(miss)
                    known.setdefault(kind,[]).append(r.dependency)
                log.write(json.dumps(dict(type='cache_classification',query=int(query_ids[qid]),kind=kind,
                    requested_objects=len(r.ids),miss_objects=len(miss),
                    address_known_ps={name:phase_times[name][r.dependency] for name in models},
                    miss_decision_ready_ps={name:phase_times[name][miss_dep] for name in models},
                    semantics='address knowledge and cache miss classification are distinct'))+'\n')
        if not jobs:break
        # All IDs were really produced already. Group exact matching records;
        # raw payloads also share one real GPU staging allocation per barrier.
        groups={kind:np.unique(np.concatenate(rows)) for kind,rows in missing.items()}
        physical_ranges={kind:engine.a.ranges(kind,ids) for kind,ids in groups.items()}
        rounded=sum(((address%64+length+63)//64)*64 for rr in physical_ranges.values() for address,length in rr)
        payload_bytes=sum(length for rr in physical_ranges.values() for _,length in rr)
        union_total+=rounded;physical_total+=payload_bytes;destination_charge=rounded
        commit(len(engine.phases))
        for name,model in models.items():
            tokens=[];submission=model.now_ps
            for kind,ranges in physical_ranges.items():
                legal=max(phase_times[name][dep] for dep in known[kind])
                tokens.extend(model.submit_ranges(ranges,at_ps=submission,known_at_ps=legal))
            for _ in tokens:
                token=model.next_ready();model.release(token);del model.requests[token['id']]
            log.write(json.dumps(dict(type='window_read_barrier',model=name,submit_ps=submission,
                complete_ps=model.now_ps,queries=[int(query_ids[j[0]]) for j in jobs],segments=len(tokens),
                logical_payload_bytes=payload_bytes,rounded_destination_bytes=rounded,
                actual_delivery='exact kind/ID union; GPU scatter and gather separately measured'))+'\n')
        staging={}
        for kind,ids in groups.items():
            data=engine.upload(engine.a.fetch(kind,ids))
            # Actual RMM payload now replaces its logical future destination.
            # Receiver remains an independent, always charged 64 MiB resource.
            destination_charge-=sum(((address%64+length+63)//64)*64 for address,length in physical_ranges[kind])
            if kind in engine.payload_cache:
                di=engine.upload(ids.astype(np.int64));start=len(engine.phases)
                with engine.phase('payload_cache_fill'):
                    engine.payload_cache[kind][di]=data
                    engine.cache_valid[kind][di]=True
                commit(start)
            else:staging[kind]=data
        # Logical arrivals now have real GPU-backed equivalents. Cached data
        # cannot be consumed until both the read and actual fill have finished.
        following=[]
        for qid,r,ranges in jobs:
            kinds=('codes','adj') if r.kind=='region' else (r.kind,);payload=[]
            for kind in kinds:
                if kind in engine.payload_cache:
                    start=len(engine.phases)
                    with engine.phase('payload_cache_gather'):
                        part=engine.payload_cache[kind][components[(qid,kind)]]
                else:
                    indices=np.searchsorted(groups[kind],r.ids)
                    assert np.array_equal(groups[kind][indices],r.ids)
                    di=engine.upload(indices.astype(np.int64));start=len(engine.phases)
                    with engine.phase('same_barrier_union_gather'):
                        part=staging[kind][di]
                commit(start,qid);payload.append(part)
            stats[qid]['reads']+=len(r.ids);stats[qid]['rounds']+=1
            stats[qid]['payload_bytes']+=sum(length for _,length in ranges)
            log.write(json.dumps(dict(type='algorithm_read',query=int(query_ids[qid]),kind=r.kind,
                count=len(r.ids),ids_sha256=sha(r.ids),reason=r.reason,dependency_phase=r.dependency,
                original_address_known_ps={name:phase_times[name][r.dependency] for name in models},
                ranges=ranges if len(ranges)<128 else None,range_count=len(ranges)))+'\n')
            supplied=tuple(payload) if r.kind=='region' else payload[0]
            pending[qid]=advance(qid,supplied)
            if pending[qid] is not None:following.append(qid)
        active=following;destination_charge=0
    transfers=engine.transfers[transfer_begin:]
    if profiling:profiler.stop()
    return [results[i] for i in range(len(queries))],dict(query_ids=list(map(int,query_ids)),
        per_query=stats,gpu_event_ms=gpu_total,pci_h2d_ms=sum(t['pci_h2d_ms'] for t in transfers),
        pci_feedback_d2h_ms=sum(t['pci_d2h_ms'] for t in engine.feedback_transfers[feedback_begin:]),
        pci_feedback_d2h_bytes=sum(t['bytes'] for t in engine.feedback_transfers[feedback_begin:]),
        host_harness_s=time.perf_counter()-wall,conservative_peak_budget_bytes=peak_budget,
        actual_union_delivery_bytes=union_total,actual_union_payload_bytes=physical_total,
        scope='actual lazy GPU payload cache + same-barrier shared payload; serial GPU/window barriers; not strongest asynchronous kernel')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/kec23008');p.add_argument('--org',choices=list('ABC'),required=True)
    p.add_argument('--backend',choices=['cpu','gpu'],default='gpu');p.add_argument('--offset',type=int,default=0);p.add_argument('--count',type=int,default=32)
    p.add_argument('--ready',type=int,default=32);p.add_argument('--beam',type=int,default=768);p.add_argument('--width',type=int,default=4)
    p.add_argument('--rerank',type=int,default=128);p.add_argument('--probes',type=int,default=512);p.add_argument('--local-steps',type=int,default=16)
    p.add_argument('--router-beam',type=int,default=1024);p.add_argument('--router',type=Path);p.add_argument('--build-router',action='store_true')
    p.add_argument('--native-router',type=Path,default=Path(__file__).with_name('centroid-cagra-index.bin'))
    p.add_argument('--a-router',choices=['graph','centroid'],default='graph')
    p.add_argument('--gt',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--budget-gib',type=float,default=8)
    p.add_argument('--warmup',type=int,default=1,help='training q0 warmup for CUDA JIT; no serving cache survives')
    p.add_argument('--full-events',action='store_true',help='save all model events for first actual ready window as gzip JSONL')
    p.add_argument('--payload-cache',choices=['lazy','off'],default='lazy')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assets=Assets(a.root,a.router)
    if a.build_router:
        target=a.out/'centroid_knn32.npy';np.save(target,build_router(assets.centers));print(target);return
    if a.backend=='gpu':
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        # Native cuVS and CuPy share one limiter; cached CuPy blocks stay charged.
        limit=int(a.budget_gib*1024**3)-64*1024**2-assets.position.nbytes
        mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),limit))
        rmm.mr.set_current_device_resource(mr)
        pool=cp.cuda.MemoryPool(rmm_cupy_allocator);cp.cuda.set_allocator(pool.malloc)
    engine=Engine(assets,a.backend,a.beam,a.width,a.rerank,a.probes,a.local_steps,a.router_beam)
    if a.backend=='gpu':engine.memory_usage=lambda:int(mr.allocation_counts.current_bytes)
    if a.org=='A' and a.backend=='gpu':engine.enable_native_router(a.native_router,a.a_router)
    if a.payload_cache=='lazy':engine.enable_payload_cache(a.org)
    warm_start=time.perf_counter();warm_metrics=[]
    if a.backend=='gpu' and a.warmup:
        # Warm the actual ready-window shapes with training queries, without
        # modeled media time or profiler capture. Actual cache/gather still run.
        engine.profile_done=True
        for _ in range(a.warmup):
            warm_result,warm_stat=run_window(engine,assets.queries[:a.ready],a.org,{},range(a.ready),io.StringIO(),int(a.budget_gib*1024**3))
            warm_metrics.append(warm_stat);del warm_result
        for valid in engine.cache_valid.values():valid.fill(False)
        engine.xp.cuda.get_current_stream().synchronize()
        engine.phases.clear();engine.transfers.clear();engine.feedback_transfers.clear();engine.route_history.clear()
        engine.profile_done=False
    warmup_seconds=time.perf_counter()-warm_start
    models={name:HBFModel(Config(mode=name,trace_limit=1000)) for name in ('L3','P3')}
    event_file=gzip.open(a.out/'model-events-first-window.jsonl.gz','wt',compresslevel=1) if a.full_events else None
    if event_file:
        for name,model in models.items():model.trace_sink=lambda row,name=name:event_file.write(json.dumps(dict(model=name,**row))+'\n')
    answers=[];distances=[];windows=[];start=time.perf_counter()
    with open(a.out/'timeline.jsonl','w') as log:
        for lo in range(a.offset,a.offset+a.count,a.ready):
            hi=min(lo+a.ready,a.offset+a.count)
            result,metrics=run_window(engine,assets.queries[lo:hi],a.org,models,range(lo,hi),log,int(a.budget_gib*1024**3))
            answers.extend(r['ids'] for r in result);distances.extend(r['distances'] for r in result);windows.append(metrics)
            for model in models.values():model.trace_sink=None
            np.save(a.out/'answers.partial.npy',np.asarray(answers));log.flush()
            print(json.dumps(dict(completed=hi-a.offset,host_s=time.perf_counter()-start,gpu_ms=metrics['gpu_event_ms'])),flush=True)
    if event_file:event_file.close()
    ans=np.asarray(answers,np.int64);np.save(a.out/'answers.npy',ans);np.save(a.out/'distances.npy',np.asarray(distances,np.float32))
    if engine.route_history:np.save(a.out/'routes.npy',np.asarray(engine.route_history))
    valid=ans.shape==(a.count,10) and bool(np.all((ans>=0)&(ans<assets.n))) and all(len(np.unique(row))==10 for row in ans)
    summary=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},valid_ids_and_unique=valid,
        actual_gpu_measurement=a.backend=='gpu',models={k:v.summary() for k,v in models.items()},windows=windows,
        answers_sha256=sha(ans),storage_bytes=assets.storage_bytes,metadata_bytes=assets.metadata_bytes(),
        warmup_seconds=warmup_seconds,warmup_query_range=[0,a.ready],warmup_metrics=warm_metrics,
        warmup_scope='full training ready-window; actual GPU cache/gather/JIT warm; then all validity maps and model state reset cold; allocator workspace retained',
        payload_cache=dict(mode=a.payload_cache,initially_valid_objects=0,
            cache_bytes=sum(x.nbytes+engine.cache_valid[k].nbytes for k,x in engine.payload_cache.items()),
            policy='direct-address codes/adj slots, lazy fill, no eviction at feasible 8GiB point; persists across windows',
            raw_cache='same-barrier shared payload only; no cross-window raw cache'),
        allocated_gpu_pool_and_native_bytes=None if a.backend=='cpu' else engine.memory_usage(),
        peak_gpu_pool_and_native_bytes=None if a.backend=='cpu' else int(mr.allocation_counts.peak_bytes),
        full_event_scope=None if not a.full_events else [a.offset,min(a.offset+a.ready,a.offset+a.count)],
        source_sha256={str(p.name):file_sha(p) for p in [Path(__file__),Path(__file__).with_name('engine.py'),
            Path(__file__).with_name('assets.py'),Path(__file__).resolve().parents[1]/'model/hbf_model.py']},
        ground_truth_sha256=None if not a.gt else file_sha(a.gt),
        native_router_sha256=file_sha(a.native_router) if a.org=='A' and a.a_router=='graph' and a.native_router.exists() else None,
        gpu_architecture='RTX A6000 GDDR6, not HBM; conditional HBF model',
        feedback_transport_scope='All explicit Engine.host D2H bridges are outside compute phases and main conditional clocks; separately measured with GRAPH_FUNCTIONAL_D2H. CuPy internal control synchronization remains implementation cost.',
        host_harness_s=time.perf_counter()-start,strong_kernel_baseline=False,
        hbf_performance_claim_allowed=False,model_compute_valid=a.backend=='gpu',
        limitations=['serial window read barriers','CuPy frontier/top-k correctness implementation',
                     'no cross-window raw-vector cache','GPU phase events include host launch gaps',
                     'CPU mode provides correctness only; modeled clocks omit compute'])
    if a.gt:
        truth=np.load(a.gt,mmap_mode='r')[a.offset:a.offset+a.count,:10]
        assert len(truth)==a.count
        recalls=np.array([len(set(x)&set(y))/10 for x,y in zip(ans,truth)])
        np.save(a.out/'recall.npy',recalls);summary['recall_at_10']=float(recalls.mean());summary['recall_gate']=bool(recalls.mean()>=.96)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('windows','models')}),flush=True)
    if not valid:raise RuntimeError('invalid final IDs')


if __name__=='__main__':main()
