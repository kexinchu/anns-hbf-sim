"""Select a batch by service replay, then validate open Poisson arrivals online."""
import json
import sys
import time
import numpy as np

from bench import Bench, MODES, S, LAT_MS, TARGET

def forecast(times,b):
    rng=np.random.default_rng(619)
    groups=8192
    # The last arrival releases each full batch. Prefix maxima solve the FCFS queue.
    gaps=rng.exponential(size=(groups,b))
    stamps=np.cumsum(gaps.sum(axis=1))
    fill=(gaps.cumsum(axis=1)[:,-1]-gaps.cumsum(axis=1).mean(axis=1))
    svc=rng.choice(times,groups)
    prefix=np.cumsum(svc)
    bound=1000*b/np.mean(times)
    for f in np.arange(.995,.049,-.005):
        rate=bound*f
        arr=stamps*(1000/rate)
        start_offset=np.maximum.accumulate(arr-np.r_[0,prefix[:-1]])
        means=(prefix+start_offset-arr+fill*(1000/rate))[512:]
        if means.mean()<=LAT_MS:
            return rate
    return 0.

def trial(ep,mode,b,rate,seed,duration=1.15):
    rng=np.random.default_rng(seed)
    group_count=max(40,round(rate*duration/b))
    stamps=np.cumsum(rng.exponential(1000/rate,(group_count,b)).ravel()).reshape(-1,b)
    # Use the fixed held-out workload in a shuffled sequence of complete batches.
    positions=256+b*rng.integers(0,1024//b,group_count)
    media=mode not in ('vram','vram-exact','dram','nvme')
    ep.request(128,b,mode)
    start=time.perf_counter_ns()
    done=0.
    delay=[]
    busy=[]
    for stamp,pos in zip(stamps,positions):
        release=stamp[-1]
        if media:
            begin=max(done,release)
        else:
            left=release-(time.perf_counter_ns()-start)/1e6
            if left>0.12:time.sleep((left-.06)/1000)
            while (time.perf_counter_ns()-start)/1e6<release: pass
            begin=(time.perf_counter_ns()-start)/1e6
        ms,*_=ep.request(pos,b,mode)
        done=begin+ms if media else (time.perf_counter_ns()-start)/1e6
        delay.append(done-stamp)
        busy.append(done-begin)
    trim=group_count//5
    delays=np.array(delay)[trim:]
    elapsed=done-(stamps[trim-1,-1] if trim else 0)
    return {'lat_ms':float(delays.mean()),'p99_ms':float(np.percentile(delays,99)),
            'late_mean_ms':float(delays[len(delays)//2:].mean()),
            'busy':float(np.mean(busy[trim:])*rate/(1000*b)),
            'realized_offered_qps':(group_count-trim)*b*1000/(stamps[-1,-1]-stamps[trim-1,-1]),
            'completed_qps':(group_count-trim)*b*1000/elapsed,'n':delays.size}

def validate(ep,mode):
    directory=S/'results'
    configs=[]
    for b in (1,8,32,64,128):
        d=json.loads((directory/f'{ep.count}m.{mode}.{b}.json').read_text())
        if d['recall']>=TARGET:
            configs.append((forecast(d['ms'],b),b))
    if not configs: raise RuntimeError(f'no recall-qualified {mode}')
    attempts=[]
    best=None
    for pred,b in sorted(configs,reverse=True)[:2]:
        if not pred:continue
        # Bracket and refine the highest passing offered rate; common random seeds.
        high=None
        rate=pred*.96
        low=0.
        for step in range(5):
            rate=round(rate,1)
            if rate<=0:break
            trials=[trial(ep,mode,b,rate,seed) for seed in (1123,8101)]
            passed=all(s['lat_ms']<=LAT_MS and s['busy']<1. for s in trials)
            entry=dict(rate=rate,b=b,pass_slo=passed,trials=trials)
            attempts.append(entry)
            if passed:
                if best is None or rate>best['rate']:best=entry
                low=max(low,rate)
                rate=(low+high)/2 if high else rate*1.08
            else:
                high=rate if high is None else min(high,rate)
                rate=(low+high)/2 if low else rate*.84
            if low and high and high/low<1.04:break
    if best is None:
        print('no passing load',mode,configs,flush=True)
    out=dict(mode=mode,count=ep.count,best=best,attempts=attempts,forecasts=configs)
    (directory/f'load-{ep.count}m-{mode}.json').write_text(json.dumps(out,indent=2))
    print('load',ep.count,mode,best,flush=True)

if __name__=='__main__':
    count=int(sys.argv[1])
    ep=Bench(count)
    ep.params=json.loads((S/'results'/f'{count}m.cal.json').read_text())['picked']
    # Touch host backing before DRAM validation. NVMe uses O_DIRECT throughout.
    ep.raw[:,0,0].astype('f8').sum()
    if 'vram-exact' in sys.argv[2:]:
        import cupy as cp
        ep.device_corpus=cp.asarray(ep.raw)
    for m in sys.argv[2:] or MODES:validate(ep,m)
    ep.memory()
    ep.disk.disk_close()
    ep.lib.ivf_close(ep.handle)
