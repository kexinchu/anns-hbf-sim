"""Recheck resident and modeled HBF reference points against the tuned challengers."""
import json
import mmap
import sys
from pathlib import Path

import cupy as cp
import numpy as np
from load import forecast, trial
from qualify import qualifies
from live_bandwidth import matched_trials
from bandwidth import group_counts
from service import OUT, freeze, small
from spill import Spill

DEST = Path("build/strongrefs")
DEST.mkdir(exist_ok=True)
SEEDS = (12933, 84519)

def measured(ep, mode, batch, rate, seed, duration):
    # Count the raw + spill page bytes for precisely the post-warmup answers.
    counts = []
    original = ep.request
    def counted(start, b, m):
        result = original(start, b, m)
        counts.append((result[2] + getattr(ep, "code_pages", 0)) * 4096)
        return result
    ep.request = counted
    try:
        run = trial(ep, mode, batch, rate, seed, duration)
    finally:
        ep.request = original
    queries = run['n']
    bytes_read = sum(counts[-(queries // batch):])
    run['path_gbs'] = bytes_read * run['completed_qps'] / queries / 1e9
    return run

def run(size, mode):
    ep = Spill(size) if size == 30 else small(size)
    p = {1:20,10:200,30:480}[size]
    ep.params = {'fixed': (p,256)}
    if size == 30:
        for data in (ep.raw, ep.ext):
            data._mmap.madvise(mmap.MADV_RANDOM)
        ep.k = 512
        ep.freeze_short(p)
    else:
        freeze(ep,1,p)
    if mode == 'vram-exact':
        ep.device_corpus = cp.asarray(ep.raw)
    previous = json.loads((OUT / f'{size}m.{mode}.load.json').read_text())['best']
    expected = np.load(OUT / f'{size}m.strict.answers.npy')
    batch = previous['b']
    maximum = 32 if size==30 else 128
    batches = sorted({batch, max(1,batch//2), min(maximum,2*batch)})
    screen = []
    for b in batches:
        ep.request(0,b,mode)
        times = []
        for offset in range(0,1024,b):
            ms, ids, _, _ = ep.request(256+offset,b,mode)
            assert np.array_equal(np.sort(ids,axis=1),np.sort(expected[offset:offset+b],axis=1))
            times.append(ms)
        pred = forecast(times,b)
        screen.append(dict(b=b, pred=pred, times=times))
    ep.memory()
    recall = float((expected[:,:,None]==ep.truth[256:,None,:]).any(axis=1).mean())
    rates = {}
    for option in sorted(screen,key=lambda x:x['pred'],reverse=True)[:2]:
        b = option['b']
        if option['pred']<=0: continue
        for factor in (1.02,.95,.88):
            rate = round(option['pred']*factor,1)
            t = measured(ep,mode,b,rate,7017,2.)
            if qualifies(t,rate):
                rates[b] = rate
                break
    rates.setdefault(batch, previous['rate']*.94)
    tries = []
    for iteration in range(12):
        batch = max(rates,key=rates.get)
        rate = rates.pop(batch)
        trials = [measured(ep,mode,batch,rate,seed,8.) for seed in SEEDS]
        ok = all(qualifies(t, rate) for t in trials)
        tries.append(dict(b=batch,rate=rate, passed=ok, trials=trials))
        print(size,mode,batch,round(rate),ok,[round(t['lat_ms'],2) for t in trials],flush=True)
        if ok: break
        if not rates or (batch-1)*500/(rate*.92)+np.mean(next(x['times'] for x in screen if x['b']==batch))<10:
            rates[batch] = round(rate*.92,1)
    if not ok: raise RuntimeError('No qualifying rate')
    light = []
    if mode != 'vram-exact':
        label_file=(f'{size}m.p{p}.k512.final.npz' if size==30 else f'{size}m.p{p}.shared.npz')
        with np.load(OUT/label_file) as f:
            labels=f['ids'][256:]
        short=np.load(OUT/f'{size}m.p{p}.k512.short.npy')[256:] if size==30 else np.zeros((1024,0),'i4')
        counts=group_counts(labels,short,1)
        light=matched_trials(ep,mode,counts[:,:2].sum(axis=1)*4096)
    ep.memory()
    path = DEST/f'{size}m.{mode}.json'
    path.write_text(json.dumps(dict(size=size,mode=mode,batch=batch,recall=recall,
        peak_gib=ep.peak/2**30, screen=screen, attempts=tries, best=tries[-1], matched=light),indent=2))
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
