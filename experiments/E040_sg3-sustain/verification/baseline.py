"""Independent E039 stable input bounds and P1 trigger oracle for E040."""
import csv
import hashlib
import json
from pathlib import Path
from fractions import Fraction
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = ROOT / 'experiments/E039_gpu-ftl-sg3/results/stable-001'
N = 11_559_448
TICKS = 3_000_000_000_000
LIMIT = 1024 * TICKS // 38_000


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(p):
    with p.open() as f:
        return [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]


def alarm_oracle(blocks, fees, threshold=1_000_000, seed=3301):
    # Every logical public block has 256 rows. Eight such blocks at the
    # same stripe share each of the eight plane erase units.
    key_space = 2048 * 256
    counts = (np.arange(key_space, dtype=np.int64)*2654435761+seed) % threshold
    history = []
    pos = 0
    for i, r in enumerate(fees, 1):
        n = r['pages']
        counts += np.bincount(blocks[pos:pos+n], minlength=key_space)
        for k in np.flatnonzero(counts >= threshold):
            group = (int(k) // 2048) * 256 + int(k) % 256
            history.append(dict(epoch=i, logical_key=int(k), count=int(counts[k]), erase_group=group))
            counts[k] -= threshold
        pos += n
    assert pos == N
    return history


def bound(fs, stride):
    # Relax dependencies. Start with unlimited query and score concurrency.
    # Each slot still requires all n issues before its own score can finish.
    release = [0, 0]
    next_issue = 0
    issued = [0, 0]
    for i, f in enumerate(fs):
        j = i % 2
        ready = max(release[j], f['front_ticks']) + f['publish_ticks']
        first = max(ready, next_issue)
        last = first + (f['pages'] - 1) * stride
        next_issue = last + stride
        issued[j] += f['pages']
        release[j] = last + sum(f[k] for k in ('pre_ticks','free_ticks','post_ticks'))
    return max(release)


def port_boundary(fs):
    lo, hi = 0, LIMIT // N + 1
    assert bound(fs,lo) <= LIMIT < bound(fs,hi)
    while lo+1 < hi:
        m = (lo+hi)//2
        if bound(fs,m) <= LIMIT:lo=m
        else:hi=m
    return dict(max_interval_ticks=lo, max_interval_ns=lo/3000, min_Mpages_s=3_000_000/lo,
                optimistic_ticks=bound(fs,lo), first_impossible_ticks=bound(fs,hi))


def audit(rep):
    manifest = json.loads((BASE/'run.json').read_text())
    assert manifest['status']=='completed' and manifest['exit_code']==0
    def path(name):
        p = BASE / 'raw' / name
        assert manifest['raw_sha256'][str(p.relative_to(ROOT))] == digest(p)
        return p
    tag = f'plane-2-r{rep}/'
    fees = [r for r in rows(path('input/fees.csv')) if r['rep']==rep]
    groups = rows(path(tag+'groups.csv'))
    bells = rows(path(tag+'bells.csv'))
    ack = np.memmap(path(tag+'ack.u32'), '<u4', 'r')
    raw = path(f'input/commands{rep}.bin')
    cmds = np.memmap(raw, '<u4', 'r').reshape(N,4)
    assert len(ack) == N and ack.max() < N and np.all(np.bincount(ack)==1)
    for i in range(0, N, 1<<18):
        chunk = ack[i:i+(1<<18)]
        assert np.all(chunk < np.arange(i,i+len(chunk))+20_000)
    stats=json.loads(path(tag+'stats.json').read_text())
    assert len(groups)==len(fees)==32 and len(bells)==45163
    starts = [0]
    widths = {}
    pages = np.empty(N, dtype=np.uint32)
    rates = []
    pos = 0
    for i, (f,g) in enumerate(zip(fees,groups,strict=True)):
        n = g['pages']
        assert f['pages']==n and (g['batch'],g['group'])==divmod(i,2)
        first = starts[-1]
        a, d, cw, e = cmds[first:first+n].T
        assert np.all((cw >= 64) & (cw < 80)) and np.all(e==i+1)
        assert np.all(a%64==0) and np.all(a<1<<29)
        assert n<=524288 and np.array_equal(np.sort(d),np.arange(n)+524288*(i%2))
        pages[first:first+n] = a//64*16+(cw-64)
        b = bells[pos:pos+(n+255)//256]
        for j,x in enumerate(b):
            assert (x['epoch'],x['first_ordinal'],x['count']) == (i+1, first+256*j, min(256,n-256*j))
            assert x['visible_ticks'] <= x['consume_ticks']
            if j:
                dt = x['consume_ticks']-b[j-1]['consume_ticks']
                rates.append(256*TICKS/dt/1e6)
        pos += len(b)
        starts.append(first+n)
    assert starts[-1]==N and pos==len(bells)
    assert np.max(pages) < 9_375_000
    blocks = (pages//65536)*256 + pages%256
    alarms = alarm_oracle(blocks,fees)
    interval_counts = np.bincount(pages%2048, minlength=2048)
    cold_counts = np.bincount(np.unique(pages)%2048, minlength=2048)
    for k in (1,2,4,8):
        peak = int(interval_counts.reshape(-1,256*k).sum(axis=0).max())
        compulsory = int(cold_counts.reshape(-1,256*k).sum(axis=0).max())
        widths[k]=dict(peak_load=peak, compulsory_max=compulsory,
                       cold_qps_cap=1024e6/(2.034*peak),
                       perfect_reuse_cap=1024e6/(2.034*compulsory),
                       media_TBs=256*k*4096/2034000)
    assert stats['cache_hits']==0 and stats['senses']==N
    ticks=stats['wall_ticks']
    assert groups[-1]['end']==ticks
    return dict(rep=rep,sq=digest(raw),ack=digest(path(tag+'ack.u32')), width=widths,
                alarms=alarms,wall_ticks=ticks,qps=1024*TICKS/ticks,
                budget_slack_us=(LIMIT-ticks)/3e6,
                max_doorbell_interval_rate_Mpages_s=max(rates), min_issue=port_boundary(fees),
                mean_service_per_page_ns=ticks/3000/N,
                first_miss_count=int(cold_counts.sum()))


if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require assertions')
    rate = Fraction(38000*N,1024)
    print(json.dumps(dict(manifest=digest(BASE/'run.json'),deadline_ticks=LIMIT,
                     min_pages_s=float(rate),receive_GBs=float(rate*4096/1_000_000_000),
                     sq_GBs=float(rate*16/1_000_000_000), cq_GBs=float(rate*16/1_000_000_000),
                     doorbell_per_s=float(Fraction(45163*38000,1024)),
                     cases=[audit(rep) for rep in range(2)]),indent=2))
