"""Independent arrival clock, one FIFO B32 worker and real host-to-GPU-to-IDs search."""
import argparse
import ctypes
import errno
import fcntl
import functools
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

BATCH=32
BURN_BATCHES=4
RATES=(2000,6500)
SEED=315031
POLICIES=('independent','single_sponsor')
CLOCK=time.CLOCK_MONOTONIC


class Timespec(ctypes.Structure):
    _fields_=[('sec',ctypes.c_long),('nsec',ctypes.c_long)]


def emit(pipe):
    """This process never observes GPU service or waits for a previous result."""
    sleep=ctypes.CDLL(None).clock_nanosleep
    sleep.argtypes=(ctypes.c_int,ctypes.c_int,ctypes.POINTER(Timespec),ctypes.c_void_p)
    pipe.send('ready')
    epoch, offsets=pipe.recv()
    released=[]
    for i,offset in enumerate(offsets):
        due=epoch+int(offset)
        if time.monotonic_ns()<due:
            deadline=Timespec(*divmod(due,1_000_000_000))
            while True:
                code=sleep(CLOCK,1,ctypes.byref(deadline),None)
                if code!=errno.EINTR: break
            if code: raise OSError(code,'clock_nanosleep')
        released.append(time.monotonic_ns()-epoch)
        if len(released)==BATCH:
            pipe.send((i//BATCH,released))
            released=[]
    pipe.close()


def one_stream(search,queries,train,policy,offsets,reference,truth):
    batches=[np.ascontiguousarray(train[i*BATCH:(i+1)*BATCH]) for i in range(BURN_BATCHES)]
    batches.extend(queries[i:i+BATCH] for i in range(0,len(queries),BATCH))
    context=get_context('spawn')
    consumer,producer=context.Pipe()
    process=context.Process(target=emit,args=(producer,))
    process.start()
    producer.close()
    raw=[]
    outputs=[]
    try:
        assert consumer.recv()=='ready'
        epoch=time.monotonic_ns()+20_000_000
        consumer.send((epoch,offsets))
        for i,group in enumerate(batches):
            tag,real=consumer.recv()
            assert tag==i and sorted(real)==real and all(t>=p for t,p in zip(real,offsets[BATCH*i:BATCH*(i+1)]))
            start=time.monotonic_ns()-epoch
            got,stages=search(group,policy,multiplier=1.)
            finish=time.monotonic_ns()-epoch
            assert start>=real[-1] and (not raw or start>=raw[-1]['finish_ns'])
            raw.append(dict(actual_arrival_ns=real,start_ns=start,finish_ns=finish,ready_to_ids_ms=stages['total']))
            outputs.append(got)
    finally:
        consumer.close()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
    assert process.exitcode==0 and len(outputs)==36
    hits=0
    spans={name:[] for name in ('formation','queue','dispatch','service','actual_response','planned_response','emitter_lag')}
    for i in range(BURN_BATCHES,len(batches)):
        b=i-BURN_BATCHES
        record=raw[i]
        value=outputs[i]
        ordered=hashlib.sha256(value.tobytes()).hexdigest()
        batch_hits=int((value[:,:,None]==truth[b*BATCH:(b+1)*BATCH,None,:]).any(2).sum())
        assert ordered==reference[b][policy]['ordered_host_u32_ids_sha256']
        assert batch_hits==reference[b][policy]['hits']
        hits+=batch_hits
        record.update(ordered_ids_sha256=ordered,hits=batch_hits)
        scheduled=np.asarray(offsets[BATCH*i:BATCH*(i+1)])
        actual=np.asarray(record['actual_arrival_ns'])
        previous_finish=raw[i-1]['finish_ns']
        start,finish=record['start_ns'],record['finish_ns']
        queue=max(previous_finish-actual[-1],0)
        dispatch=start-max(previous_finish,actual[-1])
        formation=actual[-1]-actual
        service=finish-start
        assert np.all(formation+queue+dispatch+service==finish-actual)
        parts=(formation,queue,dispatch,service,finish-actual,finish-scheduled,actual-scheduled)
        for name,v in zip(spans,parts,strict=True):
            spans[name].extend(np.broadcast_to(v,(BATCH,)).tolist())
    summary={}
    for key,vals in spans.items():
        ms=np.asarray(vals)/1e6
        summary[key]=dict(mean=float(np.mean(ms)),p50=float(np.median(ms)),p95=float(np.quantile(ms,.95)),
                          p99=float(np.quantile(ms,.99)))
    return dict(hits=hits,request_ms=summary),raw


def pilot(search,queries,truth,train,repeats,*,reference,raw_path):
    assert len(queries)==1024 and len(np.unique(queries,axis=0))==len(queries)
    assert len(np.unique(np.concatenate([train[:128],queries]),axis=0))==1152
    for policy in POLICIES:
        for b in range(4): search(np.ascontiguousarray(train[(b+4)*BATCH:(b+5)*BATCH]),policy)
    rand=np.random.default_rng(SEED)
    orders={r:rand.permutation(np.arange(repeats)%2).tolist() for r in RATES}
    trials=[]
    with gzip.open(raw_path,'wt') as ledger:
        for rep in range(repeats):
            for rate in rand.permutation(RATES).tolist():
                seed=SEED+rate+100_000*rep
                rng=np.random.default_rng(seed)
                offsets=np.rint(np.cumsum(rng.exponential(1e9/rate,len(queries)+128))).astype('i8').tolist()
                assert len(set(offsets))==len(offsets)
                first=orders[rate][rep]
                summary=dict(repeat=rep,rate=rate,order=[POLICIES[first],POLICIES[1-first]],seed=seed,arms={})
                for policy in summary['order']:
                    res,records=one_stream(search,queries,train,policy,offsets,reference,truth)
                    summary['arms'][policy]=res
                    ledger.write(json.dumps(dict(repeat=rep,rate=rate,policy=policy,scheduled_ns=offsets,records=records))+'\n')
                print(rate,rep,{k:round(v['request_ms']['actual_response']['mean'],3) for k,v in summary['arms'].items()},flush=True)
                trials.append(summary)
    audits=[]
    for b in range(32):
        for policy in POLICIES:
            detail={}
            got,_=search(queries[b*BATCH:(b+1)*BATCH],policy,validate=True,audit=detail)
            digest=hashlib.sha256(got.tobytes()).hexdigest()
            assert digest==reference[b][policy]['ordered_host_u32_ids_sha256']
            audits.append(dict(batch=b,policy=policy,ids_sha256=digest,**detail))
    by_rate={}
    for rate in RATES:
        pairs=[t['arms'] for t in trials if t['rate']==rate]
        table={}
        for metric in pairs[0][POLICIES[0]]['request_ms']:
            table[metric]={}
            for stat in ('mean','p50','p95','p99'):
                values=np.array([[p[arm]['request_ms'][metric][stat] for arm in POLICIES] for p in pairs])
                diff=values[:,1]-values[:,0]
                table[metric][stat]=dict(zip(POLICIES,values.mean(0).tolist()))
                table[metric][stat].update(paired_delta_ms=float(diff.mean()),paired_delta_each=diff.tolist())
        by_rate[rate]=table
    return dict(rates_qps=list(RATES),budget_multiplier=1,batch_size=BATCH,repetitions=repeats,
                warmup_train_batches=BURN_BATCHES,test_queries=len(queries),order_seed=SEED,
                status='finite synthetic open-loop pilot with a dedicated wall-clock arrival process',
                aggregation='mean of 6 independently paired stream statistics per clock rate',
                summary=by_rate,trials=trials,full_audits=audits,raw=raw_path.name)


def main():
    from batch_sponsor_e2e import run
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('reference',type=Path,help='Ready-B32 sorted run containing ordered ID digests and hits')
    p.add_argument('out',type=Path)
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    raw=args.out.with_suffix('.jsonl.gz')
    ref=json.loads(args.reference.read_text())
    args.repeats=6
    args.planner='sorted'
    args.iso_recall=False
    with (args.archive/'hbf-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result=run(args,functools.partial(pilot,reference=ref['records'],raw_path=raw))
    result['ordered_id_reference_sha256']=hashlib.sha256(args.reference.read_bytes()).hexdigest()
    result['raw_sha256']=hashlib.sha256(raw.read_bytes()).hexdigest()
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
