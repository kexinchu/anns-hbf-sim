"""Size, batch and concurrency sweep for the 16-channel, 20-us cube.

All rate trials run the physical scheduler (or a mathematically equivalent schedule).
Training uses separate query and arrival streams from independent qualification seeds.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from statistics import mean

import numpy as np

OUT = Path("build/cube_scale")
STAGES = OUT / "stages"
CONFIG = OUT / "configs"
QUAL = OUT / "qualified"
BATCHES = {1: (1,2,4,8,16,32,64,128), 10: (1,2,4,8,16,32,64,128),
           30: (1,2,4,8,16,32)}
WORKERS = (1,2,4,8,16)
SEEDS = (12933,84519)
TRAIN_SEED = 7017
TRAIN_SECONDS = 1.5
CONF_SECONDS = 8.
DESIGNS=("fixed","feedback")


def atomic(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def json_values(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    return x


def save_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def arrivals(b,rate,seed,seconds):
    # Reuse the same unit-Poisson arrival prefix for every offered rate. A second
    # RNG selects rows so that varying the group count does not change its prefix.
    groups=max(8,round(rate*seconds/b))
    ar=np.random.default_rng(seed)
    qr=np.random.default_rng(np.random.SeedSequence([seed,4096]))
    stamps=np.cumsum(ar.exponential(1000/rate,groups*b)).reshape(groups,b)
    rows=qr.integers(0,1024//b,groups,dtype="i4")
    return stamps,rows


def point_budget(raw,slots):
    reserve=int(raw["stage_buffer_bytes"])
    per=int(raw["max_slot_page_buffer_bytes"])
    metadata=int(raw["slot_metadata_bytes"])
    # The existing peak already includes the full staging reserve. Only charge
    # additional pages when all resident slots would exceed it.
    extra=max(0,slots*per-reserve)+slots*metadata
    return float(raw["peak_gib"])+extra/2**30


def measure(data,raw,b,w,policy,rate,seed,seconds,phase,details):
    import cube
    t,rows=arrivals(b,rate,seed,seconds)
    x=cube.run(data,t,rows,w,policy,trim=.2,details=details)
    x={k:json_values(v) for k,v in x.items() if np.isscalar(v) or v is None}
    return dict(x,phase=phase,seed=seed,seconds=seconds,offered_qps=rate,
                arrival_span_s=float(t[-1,-1]/1000),batch_groups=len(rows),
                memory_gib=point_budget(raw,w),recall=float(raw["recall"]))


def config(n,design,b,w,policy,data,raw,fingerprint):
    path=CONFIG/f"{n}m.{design}.b{b}.w{w}.{policy}.json"
    if path.exists():
        saved=json.loads(path.read_text())
        if saved.get('fingerprint')==fingerprint:return saved
    prefix=dict(size_m=n,design=design,b=b,workers=w,max_inflight_queries=b*w,
                policy=policy,fingerprint=fingerprint,memory_gib=point_budget(raw,w),
                recall=float(raw['recall']))
    if prefix['memory_gib']>7:
        result=dict(**prefix,status='exceeds VRAM budget',trials=[],best=None)
        atomic(path,result);return result
    # For each batch size use the same rate lattice across slot counts and schedulers.
    cap=1000*b/float(np.mean(raw['gpu_ms'].sum(axis=1)))
    step=max(5,5*round(cap/200/5))
    max_k=max(2,math.ceil(1.06*cap/step))
    train={}
    verify={}
    trial_rows=[]
    def eval_one(k,s,sec,label):
        v=measure(data,raw,b,w,policy,k*step,s,sec,label,True)
        trial_rows.append(v)
        return v
    def training(k):
        k=max(1,min(max_k,k))
        if k not in train:
            v=eval_one(k,TRAIN_SEED,TRAIN_SECONDS,"training")
            train[k]=bool(v['passed'])
        return train[k]
    def qualified(k):
        if not (1<=k<=max_k): return False
        if k not in verify:
            vals=[eval_one(k,s,CONF_SECONDS,"confirmation") for s in SEEDS]
            verify[k]=all(v['passed'] for v in vals)
        return verify[k]

    # Scan in decreasing load; latency can rise again at low load when batches
    # take too long to fill. Start with an actual 8-second upper-load diagnostic
    # even if no short run is predicted to pass.
    candidate=None
    fail=None
    fractions=(1.03,.98,.94,.89,.83,.76,.68,.58,.48,.37,.26,.17,.1)
    for fraction in fractions:
        k=max(1,min(max_k,round(cap*fraction/step)))
        if training(k):
            candidate=k
            break
        fail=k
    if candidate is not None:
        if fail and fail>candidate+1:
            lo,hi=candidate,fail
            while hi-lo>1:
                mid=(lo+hi)//2
                if training(mid):lo=mid
                else:hi=mid
            candidate=lo
        anchor=candidate
    else:
        # A narrow band near saturation can pass in the longer trace even if
        # short samples miss. Try the short run closest to the actual SLA.
        closest=min(trial_rows,key=lambda r:max(r['mean_ms'],r['late_mean_ms']))
        anchor=round(closest['offered_qps']/step)
    if qualified(anchor):
        lo=anchor
        jump=max(1,round(.04*cap/step))
        hi=min(max_k,lo+jump)
        while hi!=lo and qualified(hi):
            lo=hi
            hi=min(max_k,lo+jump)
        while hi-lo>1:
            mid=(lo+hi)//2
            if qualified(mid):lo=mid
            else:hi=mid
    else:
        hi=anchor
        jump=max(1,round(.04*cap/step))
        lo=max(1,hi-jump)
        # The independent seeds may admit slightly less load than training.
        for _ in range(9 if candidate is not None else 3):
            if qualified(lo):break
            if lo==1:break
            hi=lo
            lo=max(1,lo-jump)
        if verify.get(lo):
            while hi-lo>1:
                mid=(lo+hi)//2
                if qualified(mid):lo=mid
                else:hi=mid
    passes=[k for k,v in verify.items() if v]
    if passes:
        high=max(passes)
        if high<max_k:qualified(high+1)
        passed=[v for v in trial_rows if v['phase']=='confirmation' and v['offered_qps']==high*step]
        best=pair_summary(passed,high*step)
        status='qualified'
    else:
        best=None;status='no qualified tested point'
    result=dict(**prefix,status=status,rate_step=step,gpu_capacity=cap,
                attempted_rate_cap=max_k*step,trials=trial_rows,best=best)
    atomic(path,result)
    return result


def pair_summary(pair,rate):
    assert len(pair)==2 and all(x['passed'] for x in pair)
    keys=[k for k,v in pair[0].items() if isinstance(v,(int,float)) and not isinstance(v,bool)
          and k not in ('seed','offered_qps','seconds','arrival_span_s','batch_groups')]
    result={k:mean(x[k] for x in pair) for k in keys}
    # P95 values are means of each independent trajectory's P95. Peak is the
    # largest actually observed, regardless of which seed held it.
    for k in keys:
        if k.endswith('_max') or k.startswith('peak_'):
            result[k]=max(x[k] for x in pair)
    return dict(result,offered_qps=rate,worst_seed_mean_ms=max(x['mean_ms'] for x in pair),
                worst_seed_late_mean_ms=max(x['late_mean_ms'] for x in pair))


def equivalent(row):
    return dict(row,policy='paired',equivalent_to='natural: no nonresident code pages')


def publish(local,final=False):
    key={(r['size_m'],r['design']) for r in local.values()}
    output=[]
    for n,design in sorted(key):
        group=[r for r in local.values() if (r['size_m'],r['design'])==(n,design)]
        points={}
        for policy in ('serial','natural','paired'):
            options=[r for r in group if r['policy']==policy and r['best']]
            if not options:continue
            win=max(options,key=lambda x:(x['best']['completed_qps'],-x['workers']))
            p=dict(size_m=n,design=design,policy=policy,b=win['b'],workers=win['workers'],
                   max_inflight_queries=win['b']*win['workers'],rate_step=win['rate_step'],
                   equivalent_to=win.get('equivalent_to',''),**win['best'])
            points[policy]=p;output.append(p)
        atomic(QUAL/f'{n}m.{design}.json',dict(size_m=n,design=design,provisional=not final,
                                              points=points))
    if output:save_csv(OUT/'summary.csv',output)


def report(local):
    trials=[];configs=[]
    for key,r in sorted(local.items()):
        prefix={k:r[k] for k in ('size_m','design','policy','b','workers','max_inflight_queries')}
        prefix.update(equivalent_to=r.get('equivalent_to',''))
        for t in r['trials']:
            trials.append(dict(prefix,**t))
        configs.append(dict(prefix,status=r['status'],memory_gib=r['memory_gib'],
                            test_count=len(r['trials']),rate_step=r.get('rate_step'),
                            **{k:v for k,v in (r['best'] or {}).items() if k not in ('memory_gib',)}))
    save_csv(OUT/'all_trials.csv',trials)
    save_csv(OUT/'configurations.csv',configs)


def controls(local,prepared):
    choices=[json.loads(f.read_text()) for f in sorted(QUAL.glob('*.json'))]
    rows=[]
    for rec in choices:
        n,design=rec['size_m'],rec['design']
        for label,point in rec['points'].items():
            if label=='paired' and n!=30:continue
            b=point['b'];w=point['workers'];rate=point['offered_qps']
            raw,d=prepared[n,design,b]
            variants=[(label,w),('zero',w)]
            if label!='serial':
                variants.append(('serial',1))
                if n==30:variants.append(('natural' if label=='paired' else 'paired',w))
            for policy,s in variants:
                for seed in SEEDS:
                    x=measure(d,raw,b,s,policy,rate,seed,CONF_SECONDS,'matched control',True)
                    rows.append(dict(size_m=n,design=design,offered_policy=label,policy=policy,b=b,workers=s,**x))
    save_csv(OUT/'controls.csv',rows)


def main(jobs):
    import cube
    for directory in (OUT,CONFIG,QUAL):directory.mkdir(parents=True,exist_ok=True)
    cube.build()
    cube_version=hashlib.sha256()
    for p in (Path(__file__),Path(cube.__file__),*sorted(Path(cube.__file__).parent.glob('*.cpp'))):
        cube_version.update(p.read_bytes())
    code_id=cube_version.hexdigest()
    prepared={};local={};pending={};unscheduled=set()
    # High-throughput contenders first; also surface smaller-scale and 30M
    # operating points before the slower high-concurrency/large-batch scans.
    sizes=(1,10,30)
    batch_order=(4,16,32,8,2,64,1,128)
    for n in sizes:
        for name in DESIGNS:
            for b in BATCHES[n]:unscheduled.add((n,name,b))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while unscheduled or pending:
            for b in batch_order:
                for n in sizes:
                    for design in DESIGNS:
                        key=(n,design,b)
                        if key not in unscheduled:continue
                        path=STAGES/f'{n}m.{design}.b{b}.npz'
                        if not path.exists():continue
                        with np.load(path) as data:raw=dict(data)
                        d=cube.prepare(raw)
                        prepared[key]=(raw,d)
                        fp=hashlib.sha256((code_id+hashlib.sha256(path.read_bytes()).hexdigest()).encode()).hexdigest()
                        for w in WORKERS:
                            polys=('serial',) if w==1 else (('natural','paired') if n==30 else ('natural',))
                            for p in polys:
                                future=pool.submit(config,n,design,b,w,p,d,raw,fp)
                                pending[future]=(*key,w,p)
                        unscheduled.remove(key)
            if not pending:
                time.sleep(1);continue
            done,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            changed=False
            for f in done:
                n,design,b,w,p=pending.pop(f)
                v=f.result();local[n,design,b,w,p]=v
                if n!=30 and p=='natural':local[n,design,b,w,'paired']=equivalent(v)
                changed=True
                print(n,design,b,w,p, v['best']['offered_qps'] if v['best'] else v['status'],flush=True)
            if changed:publish(local)
    publish(local,True);report(local);controls(local,prepared)
    atomic(OUT/'sweep_protocol.json',dict(code_id=code_id,sizes=list(BATCHES),batch_sizes=BATCHES,
        worker_slots=WORKERS,train_seed=TRAIN_SEED,train_seconds=TRAIN_SECONDS,confirmation_seeds=SEEDS,
        nominal_seconds=CONF_SECONDS,trim=.2,rate_grid='nearest 5 QPS to 0.5% of batch GPU ceiling, minimum 5',
        seed_method='unit-rate exponential arrival stream; separate independently seeded query stream',
        estimated_memory='measured GPU peak + max(0, slots * worst wave bytes - 128 MiB staging reserve) + slots * retained metadata',
        confidence='two seeds each <=10 ms overall and second half, completion >=97.5% of realized arrival rate',
        qualified='highest confirmed tested completed QPS, adaptive training and independent near-threshold checks; finite sampled grid',
        paired_without_code='all results exactly equal natural: no opposite address type ever exists'))
    print('complete',len(local),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=5)
    main(p.parse_args().jobs)
