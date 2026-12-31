"""Fine-grid paired-seed SLO sweep over the frozen 30M HBF replay."""
import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import replay


OUT = replay.OUT / 'fine'
STEP = 10
TRAIN_SEED = 36097
TRAIN_SECONDS = 4.0
VERIFY_SECONDS = 8.0
BATCHES = (1, 2, 4, 8, 16)
WORKERS = (1, 2, 4)


def upper_grid(value):
    return math.ceil(value / STEP) * STEP


def optimistic_check(b, rate, seed, seconds):
    """Necessary conditions using exact arrivals and GPU work, ignoring all I/O."""
    stamps, rows = replay.arrivals(b, rate, seed, seconds)
    gpu = replay.trace(b)['gpu'].sum(1)[rows]
    trim = len(rows) // 5
    ready = stamps[:, -1]
    delays = ((ready[trim:] + gpu[trim:])[:, None] - stamps[trim:]) / replay.PS_MS
    start = stamps[trim-1, -1]
    # One GPU must perform every batch's work. No stage can execute before the
    # first full batch is ready. The last batch also requires its own GPU work.
    earliest_end = max(ready[0] + gpu.sum(), np.max(ready + gpu))
    completion_ratio = (ready[-1] - start) / (earliest_end - start)
    return dict(mean_lower_ms=float(delays.mean()), late_lower_ms=float(delays[len(delays)//2:].mean()),
                completion_fraction_upper=float(completion_ratio), possible=bool(max(delays.mean(), delays[len(delays)//2:].mean())<=10 and completion_ratio>=.975))


def run_config(config):
    b, qd, workers, mode = config
    tag = f'b{b}.qd{qd}.w{workers}.mode{mode}'
    path = OUT / (tag + '.json')
    if path.exists():
        return json.loads(path.read_text())
    data = replay.trace(b)
    gpu_cap = 1000*b/(np.mean(data['gpu'].sum(1))/replay.PS_MS)
    # Search 10% beyond the empirical GPU-only service cap. Every tested load
    # in this upper band is available to every QD and slot count of this batch.
    max_rate = upper_grid(gpu_cap*1.10)
    rates = range(STEP, max_rate+STEP, STEP)
    first = STEP
    train = {}
    verify = {}
    def evaluate(rate, seed, seconds, phase):
        result = replay.run(b, qd or 8, workers, rate, seed, seconds, mode=mode)
        return dict(phase=phase, **result)
    def train_at(rate):
        if rate not in train:
            train[rate] = evaluate(rate, TRAIN_SEED, TRAIN_SECONDS, 'training')
        return train[rate]['passed']
    if b >= 8:
        viable = []
        bounds = []
        for rate in rates:
            tests = [dict(seed=seed, **optimistic_check(b,rate,seed,VERIFY_SECONDS)) for seed in replay.SEEDS]
            if all(x['possible'] for x in tests):
                viable.append(rate)
            bounds.append(dict(rate=rate,trials=tests))
        if not viable:
            result = dict(b=b, qd=qd, workers=workers, mode=mode, peak=None, training=[], confirmations=[],
                          analytic_exclusion=True, bounds_key=f'b{b}', max_rate=max_rate, step=STEP)
            replay.save(path, result)
            if workers==1 and qd==8:
                replay.save(OUT/f'b{b}.optimistic_bounds.json', bounds)
            return result
    # Short training screens precede any independent confirmation. A common
    # 40-QPS coarse grid only localizes the window of the 10-QPS training sweep.
    for rate in range(STEP, max_rate+1, 4*STEP):
        train_at(rate)
    passes = [r for r,t in train.items() if t['passed']]
    if passes:
        anchor = max(passes)
        for rate in range(max(STEP,anchor-3*STEP),min(max_rate,anchor+7*STEP)+1,STEP):
            train_at(rate)
    else:
        # Preserve a chance to find a narrow operating island between probes.
        for rate in rates:
            train_at(rate)
    passes = [r for r,t in train.items() if t['passed']]
    if passes:
        first = max(STEP,max(passes)-4*STEP)
    def pair(rate):
        if rate not in verify:
            samples=[evaluate(rate,seed,VERIFY_SECONDS,'confirmation') for seed in replay.SEEDS]
            verify[rate] = dict(rate=rate, passed=all(t['passed'] for t in samples), trials=samples)
        return verify[rate]['passed']
    # Check every common grid point at and above the training interval. This
    # includes possible re-entrant passing points under a finite Poisson trace.
    for rate in range(first,max_rate+STEP,STEP):
        pair(rate)
    passed = [rate for rate,row in verify.items() if row['passed']]
    if not passed:
        for rate in range(first-STEP,0,-STEP):
            if pair(rate):
                passed.append(rate)
                break
    peak = max(passed) if passed else None
    if peak:
        for neighbor in (peak-STEP,peak+STEP):
            if STEP <= neighbor <= max_rate:
                pair(neighbor)
    result = dict(b=b,qd=qd,workers=workers,mode=mode,step=STEP,peak=peak,max_rate=max_rate,
                  training=[train[k] for k in sorted(train)], confirmations=[verify[k] for k in sorted(verify)])
    replay.save(path,result)
    print(tag,peak,flush=True)
    return result


def summary(groups):
    rows = []
    for depth in replay.DEPTHS:
        for name in ('serial','pipeline','zero'):
            if name=='zero':
                candidates=[g for g in groups if g['mode']==2]
            else:
                candidates=[g for g in groups if g['mode']==0 and g['qd']==depth and (g['workers']==1)==(name=='serial')]
            options=[]
            for g in candidates:
                if g['peak'] is None:
                    continue
                best = next(t for t in g['confirmations'] if t['rate']==g['peak'])
                options.append((g, best))
            g,winner = max(options,key=lambda e:mean(t['completed_qps'] for t in e[1]['trials']))
            t = winner['trials']
            assert all(x['passed'] and x['memory_gib']<=7. and x['recall']>=.95 for x in t)
            row = dict(qd=depth,policy=name,b=g['b'],workers=g['workers'],offered_qps=winner['rate'])
            metrics=('completed_qps','mean_ms','p99_ms','realized_offered_qps','completed_page_GBps','active_page_GBps',
                     'gpu_sw_busy','media_busy','concurrent_gpu_media','simultaneous_code_raw','average_qd_active','peak_qd',
                     'memory_gib','recall','code_pages_q','raw_pages_q','logical_rerank_GBps','overlap_within_media')
            row.update({k:mean(x[k] for x in t) for k in metrics})
            row.update(max_seed_mean_ms=max(x['mean_ms'] for x in t), max_seed_late_mean_ms=max(x['tail_half_mean_ms'] for x in t),
                       next_grid_qps=winner['rate']+STEP,next_grid_pass=False,training_seed=TRAIN_SEED,
                       confirmation_seeds='/'.join(map(str,replay.SEEDS)),seconds_per_seed=VERIFY_SECONDS)
            following=next((z for z in g['confirmations'] if z['rate']==winner['rate']+STEP),None)
            assert following is not None and not following['passed']
            rows.append(row)
    return rows


def main(jobs):
    OUT.mkdir(exist_ok=True)
    for b in BATCHES:
        replay.trace(b)
    replay.library()
    configs = [(b,q,w,0) for b in BATCHES for q in replay.DEPTHS for w in WORKERS]
    configs += [(b,0,w,2) for b in BATCHES for w in WORKERS]
    with ThreadPoolExecutor(jobs) as pool:
        groups = list(pool.map(run_config, configs))
    rows = summary(groups)
    replay.write_csv(replay.FIG/'hbf30_qd_summary.csv',rows)
    all_trials = [dict(config_qd=g['qd'],**t) for g in groups for t in g['training']]
    all_trials += [dict(config_qd=g['qd'],**t) for g in groups for e in g['confirmations'] for t in e['trials']]
    replay.write_csv(replay.OUT/'fine_trials.csv', all_trials)
    metadata = dict(grid_qps=STEP,mode='current shared media, work-conserving; zero media control reused across QDs',
                    training_seed=TRAIN_SEED,confirmation_seeds=replay.SEEDS,training_seconds=TRAIN_SECONDS,
                    confirmation_seconds=VERIFY_SECONDS,configs=len(groups),trial_count=len(all_trials),
                    stage_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in replay.OUT.glob('stages.b*.npz')},
                    simulator_hash=hashlib.sha256((replay.OUT/'shared.so').read_bytes()).hexdigest(),
                    selection='highest nominal passing grid point within each batch/slot count; highest completed QPS among these',
                    summary=rows)
    replay.save(replay.OUT/'fine_summary.json', metadata)
    for row in rows:
        print(row['qd'],row['policy'],row['b'],row['workers'],row['offered_qps'],round(row['completed_qps'],2),round(row['mean_ms'],3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=6)
    main(p.parse_args().jobs)
