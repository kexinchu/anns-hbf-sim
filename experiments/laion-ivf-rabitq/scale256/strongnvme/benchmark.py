"""Measure exact heldout service samples and confirm online Poisson throughput."""
import json
import sys
from pathlib import Path
import time
import numpy as np
from service import small, freeze
from spill import Spill
from qualify import qualifies
from load import forecast
from run import recall
from reader import OUT, DISK, TRACE, DirectReader, process_reads, P


def factory(n):
    cfg=json.loads((OUT/f'{n}m.tune.json').read_text())['selected']
    if n==30:
        ep=Spill(n)
        ep.k=512
        ep.freeze_short(P[n])
        ep.reader.disk_close()
        ep.reader=DirectReader(DISK/'30m.refine.pages',cfg['code'])
    else:
        ep=small(n)
        freeze(ep,1,P[n])
    ep.disk.disk_close()
    ep.disk=DirectReader(DISK/f'{n}m.f16',cfg['raw'])
    ep.params={'fixed':(P[n],256)}
    ep.memory()
    return ep


def counters(ep):
    return np.array([ep.disk.counters(),ep.reader.counters() if ep.count==30 else (0,0,0)],dtype='int64')


def services(ep,b):
    for i in (0,128):ep.request(i,b,'nvme')
    stats=[];times=[];answers=[]
    before=process_reads()
    for i in range(256,1280,b):
        old=counters(ep)
        ms,ids,_,_=ep.request(i,b,'nvme')
        stats.append(counters(ep)-old)
        times.append(ms);answers.append(ids)
    device_bytes=process_reads()-before
    answers=np.concatenate(answers)
    ref=np.load(TRACE/f'{ep.count}m.strict.answers.npy')
    assert np.array_equal(np.sort(ref),np.sort(answers)),(ep.count,b)
    stats=np.asarray(stats)
    requested=int(stats[:,:,0].sum())
    assert device_bytes>=requested,(device_bytes,requested)
    ep.memory()
    row=dict(n=ep.count,b=b,ms=times,recall=recall(answers,ep.truth[256:]),
             raw_bytes=stats[:,0,0].tolist(),code_bytes=stats[:,1,0].tolist(),
             raw_io_ns=stats[:,0,1].tolist(),code_io_ns=stats[:,1,1].tolist(),
             raw_segments=stats[:,0,2].tolist(),code_segments=stats[:,1,2].tolist(),
             process_read_bytes=device_bytes,peak=ep.peak/2**30)
    (OUT/f'{ep.count}m.b{b}.service.json').write_text(json.dumps(row))
    print('service',ep.count,b,round(np.mean(times),3),row['recall'],flush=True)
    return row


def device_traffic():
    fields=Path('/sys/block/nvme1n1/stat').read_text().split()
    return np.array([int(fields[i])*512 for i in (2,6)])


def live(ep,b,rate,seed,seconds,matched_bytes=None):
    rng=np.random.default_rng(seed)
    groups=max(40,round(rate*seconds/b))
    stamps=np.cumsum(rng.exponential(1000/rate,groups*b)).reshape(groups,b)
    positions=256+b*rng.integers(0,1024//b,groups)
    trim=groups//5
    if matched_bytes is not None:
        counted=matched_bytes[(positions[trim:]-256)//b].sum()
        desired_ms=counted/80_000.
        stamps*=desired_ms/(stamps[-1,-1]-stamps[trim-1,-1])
    ep.request(128,b,'nvme')
    base=time.perf_counter_ns()
    delays=[];busy=[];sum_latency=0.
    aborted=False
    for index,(stamp,pos) in enumerate(zip(stamps,positions)):
        if index==trim:
            c0=counters(ep);r0=process_reads();dev0=device_traffic()
        wait=stamp[-1]-(time.perf_counter_ns()-base)/1e6
        if wait>.12:time.sleep((wait-.06)/1000)
        while (time.perf_counter_ns()-base)/1e6<stamp[-1]:pass
        begin=time.perf_counter_ns()
        ep.request(pos,b,'nvme')
        done=(time.perf_counter_ns()-base)/1e6
        if index>=trim:
            delay=done-stamp
            delays.extend(delay);busy.append(done-(begin-base)/1e6)
            sum_latency+=float(delay.sum())
            # Once accrued latency alone exceeds the budget for *every* scheduled
            # response, even zero latency on every remaining query cannot qualify.
            if matched_bytes is None and sum_latency>(groups-trim)*b*10 and done-stamp[-1]>80:
                aborted=True;break
    stats=counters(ep)-c0
    device_bytes=device_traffic()-dev0
    elapsed=done-stamps[trim-1,-1]
    real_offered=len(delays)*1000/(stamps[index,-1]-stamps[trim-1,-1])
    return dict(aborted_slo=aborted,lat_ms=np.mean(delays),late_mean_ms=np.mean(delays[len(delays)//2:]),
                p99_ms=np.percentile(delays,99),busy=np.mean(busy)*rate/(b*1000),
                completed_qps=len(delays)*1000/elapsed,realized_offered_qps=real_offered,
                tier_MBps=stats[:,0].sum()/elapsed/1000,active_GBps=stats[:,0].sum()/stats[:,1].sum(),
                system_drive_read_bytes=int(device_bytes[0]),system_drive_write_bytes=int(device_bytes[1]),
                completed_bytes=int(stats[:,0].sum()),process_read_bytes=process_reads()-r0,
                completed_queries=len(delays),elapsed_ms=elapsed)


def attempt(ep,b,rate,seeds,seconds,matched_bytes=None):
    runs=[live(ep,b,rate,seed,seconds,matched_bytes) for seed in seeds]
    passed=all(not r['aborted_slo'] and qualifies(r,rate) for r in runs)
    row=dict(b=b,rate=rate,trials=runs,passed=bool(passed))
    print('load',ep.count,b,round(rate,1),[round(t['lat_ms'],1) for t in runs],passed,flush=True)
    return row


def run(n,competing_rate=0):
    ep=factory(n)
    data=[services(ep,b) for b in (1,2,4,8)]
    proposals=sorted([(forecast(d['ms'],d['b']),d['b']) for d in data],reverse=True)
    select=[];verify=[]
    for pred,b in proposals[:2]:
        if pred<=0:continue
        low=0;high=None;rate=.96*pred
        for _ in range(5):
            r=attempt(ep,b,rate,(7017,25017),2.2);select.append(r)
            if r['passed']:
                low=rate;rate=(low+high)/2 if high else low*1.12
            else:
                high=rate;rate=(low+high)/2 if low else .75*rate
            if low and high and high/low<1.07:break
    available={}
    for r in select:
        if r['passed']:available[r['b']]=max(available.get(r['b'],0),r['rate'])
    if competing_rate and max(available.values(),default=0)<competing_rate:
        out=dict(n=n,status='screened below confirmed GPU',best=None,screen=select,
                 comparison_gpu_offered=competing_rate,recall=data[0]['recall'],peak=ep.peak/2**30)
        (OUT/f'{n}m.load.json').write_text(json.dumps(out,indent=2))
        return
    if not available:available[1]=min(20.,100./np.mean(data[0]['ms']))
    best=None
    for _ in range(9):
        if not available:break
        b=max(available,key=available.get);rate=available.pop(b)
        row=attempt(ep,b,rate,(12933,84519),8.);verify.append(row)
        if row['passed']:
            best=row;break
        if rate>20 and np.mean(next(d['ms'] for d in data if d['b']==b))+(b-1)*500/(rate*.90)<10:
            available[b]=rate*.9
    bytes_trace=np.array(data[0]['raw_bytes'])+data[0]['code_bytes']
    matched=attempt(ep,1,80e6/bytes_trace.mean(),(12933,84519),8.,bytes_trace)
    if matched['passed'] and (best is None or matched['rate']>best['rate']):
        best=dict(matched,source='independently confirmed matched-traffic load')
    ep.memory()
    r=dict(n=n,recall=data[0]['recall'],peak=ep.peak/2**30,best=best,
           screen=select,confirmation=verify,matched80=matched)
    (OUT/f'{n}m.load.json').write_text(json.dumps(r,indent=2))
    print('finished',n,flush=True)


if __name__=='__main__':
    n=int(sys.argv[1])
    if '--matched-only' in sys.argv:
        ep=factory(n)
        data=json.loads((OUT/f'{n}m.b1.service.json').read_text())
        bytes_trace=np.array(data['raw_bytes'])+data['code_bytes']
        path=OUT/f'{n}m.load.json'
        results=json.loads(path.read_text())
        results['matched80_unscaled']=results['matched80']
        results['matched80']=attempt(ep,1,80e6/bytes_trace.mean(),(12933,84519),8.,bytes_trace)
        path.write_text(json.dumps(results,indent=2))
    else:
        run(n)
