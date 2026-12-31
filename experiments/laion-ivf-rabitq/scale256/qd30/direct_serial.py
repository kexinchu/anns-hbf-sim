"""Live paired serial QD cross-check: real resident GPU path, simulated media clock."""
import json
from pathlib import Path

import numpy as np

from media_check import open_model
from phase_trace import FixturePages, OUT, Spill
from qualify import qualifies

DEST = Path('build/qd30/serial-live.json')
SEEDS = [12933,84519]
RATE = 520.
SECONDS = 8


def summarize(stamps, service, media, bytes_read, b, rate=RATE):
    release = stamps[:, -1]
    done = np.empty(len(release))
    last = 0.
    for i, (arrival, ms) in enumerate(zip(release, service)):
        last = max(last, arrival) + ms
        done[i] = last
    trim = len(stamps) // 5
    delay = (done[:, None] - stamps)[trim:]
    window = done[-1] - release[trim-1]
    qps = delay.size*1000/window
    result = dict(lat_ms=delay.mean(),p99_ms=np.percentile(delay,99),
                  late_mean_ms=delay[len(delay)//2:].mean(),n=delay.size,
                  busy=service[trim:].mean()*rate/(1000*b),
                  realized_offered_qps=delay.size*1000/(release[-1]-release[trim-1]),
                  completed_qps=qps,tier_GBps=bytes_read[trim:].sum()/window/1e6,
                  useful_GBps=qps*256*1024/1e9, active_media_GBps=bytes_read[trim:].sum()/media[trim:].sum()/1e6,
                  service_ms=service[trim:].mean(),media_ms=media[trim:].mean(),pages_per_query=bytes_read[trim:].sum()/(delay.size*4096))
    result['passed']=bool(qualifies(result,rate))
    return result


def run_pair(ep, models, b, seed, expected):
    groups=round(RATE*SECONDS/b)
    rng=np.random.default_rng(seed)
    stamps=rng.exponential(1000/RATE,(groups,b)).cumsum().reshape(groups,b)
    positions=256+b*rng.integers(0,1024//b,groups)
    samples={qd: np.empty((groups,3)) for qd in models}
    for qd, model in models.items():
        model.reset(True)
        ep.hbf=model
        ep.request(128,b,'hbf-256')
    for i,start in enumerate(positions):
        pair=(8,256) if (i+SEEDS.index(seed))%2==0 else (256,8)
        byte_count=None
        for qd in pair:
            ep.hbf=models[qd]
            ms,ids,n,io=ep.request(start,b,'hbf-256')
            assert np.array_equal(ids,expected[start-256:start-256+b])
            size=(n+ep.code_pages)*4096
            if byte_count is None:
                byte_count=size
            assert size==byte_count
            samples[qd][i]=ms,io,size
    return [dict(qd=qd,b=b,seed=seed,rate=RATE,**summarize(stamps,*values.T,b))
            for qd,values in samples.items()]


def main():
    ep=Spill(30)
    ep.mode='hbf-256';ep.k=512;ep.freeze_short(480)
    ep.params={'fixed': (480,256)}
    short=np.load(OUT/'30m.p480.k512.short.npy')
    with np.load(OUT/'30m.p480.k512.final.npz') as data:
        final=data['ids']
    ep.ext=FixturePages(ep.ext,np.unique(short[short>=ep.hot_rows]//8))
    ep.raw=FixturePages(ep.raw,np.unique(final//4))
    expected=np.load(OUT/'30m.strict.answers.npy')
    models={qd:open_model(qd) for qd in (8,256)}
    result=dict(rate=RATE,seconds=SECONDS,seeds=SEEDS,batches=[2,4],
                clock='independent serial FCFS simulated clocks per depth; GPU and software executed twice per group',
                qd_order='alternate each group; reverse first depth for the second seed', rows=[])
    for b in result['batches']:
        ep.hbf=models[8]
        for start in range(256,512,b):
            ep.request(start,b,'hbf-256')
    for b,seed in ((2,SEEDS[0]),(4,SEEDS[0]),(4,SEEDS[1]),(2,SEEDS[1])):
        rows=run_pair(ep,models,b,seed,expected)
        result['rows'].extend(rows)
        ep.memory();result['peak_gib']=ep.peak/2**30
        temp=DEST.with_suffix('.tmp')
        temp.write_text(json.dumps(result,indent=2));temp.replace(DEST)
        print([(r['b'],r['seed'],r['qd'],round(r['lat_ms'],3),round(r['completed_qps'],1),r['passed']) for r in rows],flush=True)


if __name__=='__main__':main()
