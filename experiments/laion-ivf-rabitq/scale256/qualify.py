"""Screen mean latency with Poisson arrivals, then check the best rates online."""
import json
import sys
from pathlib import Path
import numpy as np
import cupy as cp
from load import forecast, trial
from bench import Bench
from spill import Spill
from service import OUT, MODES, freeze, small

def qualifies(t,rate):
    return (max(t['lat_ms'],t['late_mean_ms'])<=10 and t['busy']<1
            and t['completed_qps']>=.975*t['realized_offered_qps'])

def qualify(ep,mode):
    samples=[json.loads(f.read_text()) for f in OUT.glob(f'{ep.count}m.{mode}.[0-9]*.json')]
    options=[]
    for row in samples:
        if row['recall']<.95 or row['peak']>7:continue
        rate=forecast(row['times'],row['b'])
        if rate>0:options.append([rate,row['b']])
    summary=dict(count=ep.count,mode=mode,forecasts=options,attempts=[],best=None)
    # All arms run the same open Poisson traces. The HBF clock substitutes modeled
    # array service for fixture copies. Both checks discard their initial fifth.
    for pred,b in sorted(options,reverse=True)[:2]:
        sample=next(s for s in samples if s['b']==b)
        p=sample['p']
        if ep.count!=30:freeze(ep,b,p)
        ep.params={'fixed':(p,256)}
        lo=0.;hi=None;rate=.94*pred
        for step in range(7):
            if rate<1.:break
            rate=round(rate,1)
            pair=[trial(ep,mode,b,rate,seed,3.) for seed in (7017,25017)]
            passed=all(qualifies(t,rate) for t in pair)
            test=dict(b=b,rate=rate,trials=pair,passed=passed)
            summary['attempts'].append(test)
            if passed:
                if summary['best'] is None or rate>summary['best']['rate']:summary['best']=test
                lo=rate
                rate=(lo+hi)/2 if hi else rate*1.10
            else:
                hi=rate
                rate=(lo+hi)/2 if lo else rate*.78
            if lo and hi and hi/lo<1.06:break
            if summary['best'] and hi and hi<=summary['best']['rate']:break
    ep.memory()
    summary['peak']=ep.peak/2**30
    if not summary['best'] and samples:
        base=next(s for s in samples if s['b']==1)
        summary['unloaded_mean']=np.mean(base['times'])
        p=base['p'];ep.params={'fixed':(p,256)}
        if ep.count!=30:freeze(ep,1,p)
        if base['recall']>=.95:
            rate=round(min(20.,100./summary['unloaded_mean']),1)
            trials=[trial(ep,mode,1,rate,seed,3.) for seed in (7017,25017)]
            test=dict(b=1,rate=rate,trials=trials,passed=all(qualifies(t,rate) for t in trials))
            summary['attempts'].append(test);summary['light_load']=test
            if test['passed']:
                summary['best']=test
                lo=rate;hi=None
                for _ in range(8):
                    rate=round((lo+hi)/2 if hi else lo*2,1)
                    trials=[trial(ep,mode,1,rate,seed,3.) for seed in (7017,25017)]
                    test=dict(b=1,rate=rate,trials=trials,passed=all(qualifies(t,rate) for t in trials))
                    summary['attempts'].append(test)
                    if test['passed']:lo=rate;summary['best']=test
                    else:hi=rate
                    if hi and hi/lo<1.06:break
    (OUT/f'{ep.count}m.{mode}.load.json').write_text(json.dumps(summary,indent=2))
    print(mode,'qualified',summary['best'],flush=True)

if __name__=='__main__':
    n=int(sys.argv[1]);ep=Spill(n) if n==30 else small(n)
    modes=sys.argv[2:] or [m for m in MODES if not (n!=1 and m=='vram-exact') and not(n==30 and m=='dram')]
    if n==30:
        ep.k,p=json.loads((OUT/'30m.spillcal.json').read_text())['selected']
        ep.freeze_short(p)
    if 'dram' in modes:ep.raw[:,0,0].astype('f8').sum()
    for m in modes:
        if m=='vram-exact':ep.device_corpus=cp.asarray(ep.raw)
        if m=='dram': fixture=ep.raw;ep.raw=np.array(fixture)
        qualify(ep,m)
        if m=='dram':ep.raw=fixture
        if m=='vram-exact':ep.device_corpus=None;cp.get_default_memory_pool().free_all_blocks();ep.peak=0
