"""One open-arrival confirmation of the tested cache/read-slot allocation.
Preparation is separate from execution. No claim that it eliminates SSD slow states.
"""
import argparse
import copy
import json
from pathlib import Path
import queue
import resource
import shutil
import socket
import time
from types import SimpleNamespace
from run_reallocate import config, declared_ledger, thread_snapshot, MIB, NATIVE_CACHE_AND_BUFFER_MIB


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--inflight', type=int, choices=(32,64,128), default=128)
    ap.add_argument('--active', type=int, choices=(4,8), default=4)
    ap.add_argument('--gap', type=int, choices=(2,8,32), default=8)
    ap.add_argument('--duration', type=float, default=120)
    ap.add_argument('--rate', type=float, default=35)
    ap.add_argument('--seed', type=int, default=20261121)
    ap.add_argument('--profile', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--plan-only', action='store_true')
    args = ap.parse_args()
    if not args.tag or Path(args.tag).name != args.tag or args.tag in ('.','..'):
        ap.error('--tag must be a plain directory-name prefix')
    if not (0 < args.rate <= 1000 and 0 < args.duration <= 3600):
        ap.error('Require 0<rate<=1000 and 0<duration<=3600')
    cfg = config(args.inflight,args.active,args.gap)
    name = f'b4_d{cfg["inflight"]}_c{cfg["cache_mb"]}_a{cfg["active"]}_g{cfg["gap"]}_e{cfg["extent"]}_rate{args.rate:g}_seed{args.seed}'
    case = dict(name=name,config=cfg,start=2000,count=1024,rate=args.rate,duration=args.duration,seed=args.seed)
    plan = dict(args=vars(args),cases=[case],resource_ledger=[dict(name=name,**declared_ledger(cfg))],
        scope='Single open-arrival confirmation of a tested budget allocation. Every arrival is retained through full drain. Depth benefit is modest and does not imply elimination of SSD slow states. Not a steady-capacity or NAND service-time claim.')
    if args.plan_only:
        print(json.dumps(plan,indent=2))
        return
    assert socket.gethostname()=='kexin-server','Workloads execute remotely only'
    from native_service import Engine,NativeIO,ROOT,write,sha,np
    assert not (ROOT/(args.tag+'_plan.json')).exists(), 'Refuse to overwrite an existing plan'
    assert not (ROOT/(args.tag+'_summary.json')).exists(), 'Refuse to overwrite an existing suite'
    assert not (ROOT/(args.tag+'_'+name)).exists(), 'Refuse to overwrite a case'
    driver=Path(__file__).resolve();helper=driver.with_name('run_reallocate.py')
    driver_hash=sha(driver);helper_hash=sha(helper)
    # Eight staging slots and an eight-caller pool remain reserved for every arm.
    a=SimpleNamespace(tag=args.tag+'_init',bits=8,k=20000,active=8,
        workers=cfg['workers'],backend=4,inflight=cfg['inflight'],cache_mb=cfg['cache_mb'],
        gap=cfg['gap'],extent=cfg['extent'],start=0,count=8,rate=0,
        duration=args.duration,seed=args.seed,verify=0,trace=False,trace_queries=8,
        demands=False,profile=args.profile)
    engine=Engine(a);results=[]
    for path,h in ((driver,driver_hash),(helper,helper_hash)):
        engine.source_hashes[str(path)]=h
        shutil.copy2(path,engine.out/'source'/path.name)
    engine.manifest['source_sha256']=engine.source_hashes.copy()
    write(engine.out/'manifest.json',engine.manifest)
    plan.update(driver_sha256=driver_hash,helper_driver_sha256=helper_hash,
                init_source_snapshot=str(engine.out/'source'))
    write(ROOT/(args.tag+'_plan.json'),plan)
    try:
        # Retain exactly one context. Initial active=8 only allocated equal host slots.
        for k,v in cfg.items():setattr(a,k,v)
        a.tag=args.tag+'_'+name;a.start=2000;a.count=1024;a.rate=args.rate
        engine.out=ROOT/a.tag;engine.out.mkdir(exist_ok=False)
        rr=engine.io.resources
        assert rr['backend']==4 and rr['registered_files']==2
        assert rr['registered_buffers']==a.inflight
        assert rr['registered_buffer_bytes']==rr['buffer_bytes']==a.inflight*MIB
        assert a.cache_mb*MIB+rr['buffer_bytes']==NATIVE_CACHE_AND_BUFFER_MIB*MIB
        assert len(engine.slots)==8 and engine.io_pool._max_workers==8
        def reset():
            engine.free=queue.Queue()
            for i in range(a.active):engine.free.put(i)
            engine.rows=[];engine.io_events=[];engine.io_details=[];engine.demands=[]
            engine.profile_queries=0;engine.completed=0;engine.ref_checked=0
        reset();engine.run_closed([1793,111])
        rings=[v for v in thread_snapshot().values() if v['name'] in ('ioU0','ioU1')]
        assert len(rings)==2,'Expected two native ring threads'
        write(engine.out/'warmup.json',dict(rows=engine.rows,
            scope='Two identical real warmup queries outside serving window; not a thermal steady-state guarantee.'))
        reset();manifest=copy.deepcopy(engine.manifest)
        manifest.update(args=vars(a).copy(),allocation_active_slots=8,
            driver_sha256=driver_hash,helper_driver_sha256=helper_hash,
            run_phase='load',experiment_kind='cache_read_slot_reallocation_open',
            cache_cap_bytes=a.cache_mb*MIB,io_worker_buffer_cap_bytes=a.inflight*MIB,
            io_resources=rr,reallocation_ledger=declared_ledger(cfg),
            demand_capture=dict(enabled=False,max_requests=0,max_payload_bytes=0))
        manifest['reallocation_ledger'].update(observed_native_ring_threads=len(rings),
            host_slot_bytes=manifest['host_slot_bytes'],ring_mapping_page_bytes=rr['ring_mapping_page_bytes'],
            kernel_extra_bytes=rr['kernel_extra_bytes'])
        write(engine.out/'manifest.json',manifest)
        qids=np.arange(a.start,a.start+a.count)
        t0=thread_snapshot();u0=resource.getrusage(resource.RUSAGE_SELF)
        m0=time.monotonic_ns();w0=time.time_ns()
        # Engine writes arrival_schedule.json and runs until ALL arrivals return.
        window=engine.run_open(qids,a.rate,a.duration,a.seed)
        u1=resource.getrusage(resource.RUSAGE_SELF);t1=thread_snapshot()
        window['measurement_anchor']=dict(monotonic_ns=m0,wall_ns=w0)
        window['process_cpu']=dict(user_s=u1.ru_utime-u0.ru_utime,system_s=u1.ru_stime-u0.ru_stime,
            voluntary_context_switches=u1.ru_nvcsw-u0.ru_nvcsw,
            involuntary_context_switches=u1.ru_nivcsw-u0.ru_nivcsw,
            scope='Whole process over arrival window plus complete drain before serialization; excludes independent kernel/IRQ CPU.')
        window['thread_cpu']={tid:dict(name=v['name'],user_s=v['user_s']-t0[tid]['user_s'],
            system_s=v['system_s']-t0[tid]['system_s']) for tid,v in t1.items() if tid in t0}
        window['thread_cpu_scope']='Linux task user/system tick deltas; native ioU0/ioU1 workers. Not kernel-wide CPU.'
        assert engine.completed==engine.total==window['total']
        assert sha(driver)==driver_hash and sha(helper)==helper_hash
        result=engine.finish(window,close=False)
        assert result['requests']==window['total']
        results.append(dict(tag=a.tag,config=vars(a).copy(),reallocation_ledger=manifest['reallocation_ledger'],
            **{k:v for k,v in result.items() if k not in ('rows','window')}))
        engine.close()
        write(ROOT/(args.tag+'_summary.json'),dict(complete=True,results=results,
            driver_sha256=driver_hash,helper_driver_sha256=helper_hash,scope=plan['scope']))
        print('CASE COMPLETE',a.tag,flush=True);print('SUITE COMPLETE',1,flush=True)
    except BaseException as ex:
        engine.abort(ex)
        write(ROOT/(args.tag+'_failed.json'),dict(complete=False,error=repr(ex),results=results))
        raise


if __name__=='__main__':main()
