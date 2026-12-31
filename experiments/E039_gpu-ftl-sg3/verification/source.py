"""Independent E039 request and attribution audit from the original ranking snapshots.

Reads only archived data, never imports production code or launches a GPU.
By default computes the expected frozen wire image. With --commands also checks
each emitted GPU SQ word. --stable permits a different within-key tie order only.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
E38 = ROOT / 'experiments/E038_anns-sg3-replay'
C = json.loads((E38 / 'input/contract.json').read_text())
OLD = Path(C['source_tree'])
R = 'experiments/E036_locality-service/results'
G = 524288
T = 3000000000
sources = {}


def fingerprint(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def raw(root, run, name):
    folder = root / run
    m = json.loads((folder / 'run.json').read_text())
    p = folder / 'raw' / name
    assert m['exit_code'] == 0 and m['status'] == 'completed', folder
    path = str(p.relative_to(root))
    sha = fingerprint(p)
    assert sha == m['raw_sha256'][path], p
    sources[('2b70/' if root == OLD else 'current/') + path] = sha
    return p


def old(run, name):
    return raw(OLD, R + '/' + run, name)


def frozen(name):
    return raw(ROOT, 'experiments/E038_anns-sg3-replay/results/input-001', name)


def rows(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def price(run, fields):
    data = defaultdict(list)
    for r in rows(old(run, 'cost.csv')):
        e = float(r['ms'])
        data[tuple(r[k] for k in fields)].append((e, max(0., float(r['wall_ms'])-e)))
    return {k: median(et)*14.56128/67 + median(res) for k, v in data.items()
            for et, res in [zip(*v)]}


def check_costs():
    rt = price('host-routegemm-002', ('split', 'b'))
    fr = price('host-front-001', ('b', 'mode', 'j', 'stage'))
    tile = price('host-tilegraph-001', ('batch', 'mode', 'part', 'width'))
    span = {int(r['j']): r for r in rows(raw(ROOT,
        'experiments/E021_software-feed/results/confirm-001', 'calibration.csv'))
        if r['mode'] == 'span'}
    with np.load(raw(ROOT, 'experiments/E018_streaming-slots/results/sim-001', 'pieces.npz')) as z:
        pieces = {int(r[0]): r for r in z['geometric_64_4096']}
    fees = rows(frozen('fees.csv'))
    assert len(fees) == 64 and len(span) == 32
    def ticks(ms):
        return math.floor(ms*T + .5)
    def check(b, nt):
        r, k = divmod(b, 16)
        by = fees[2*b:2*b+2]
        lin = span[b]
        u = max(0., float(lin['wall_ms'])-float(lin['dev_ms']))
        assert abs(u - float(lin['unscaled_ms'])) < 1.e-12
        d = dict(setup=u+.010, route=rt['p'+str(r), str(k)],
                 list=fr[str(b), 'plain', '-1', 'front'],
                 tile=sum(tile[str(b), 'plain', str(j), '100'] for j in (0, 1)),
                 ctl=nt*64/256e6)
        pre = pieces[int(lin['i'])]
        assert ticks(sum(d.values())) == int(by[0]['front_ticks'])
        assert int(by[1]['front_ticks']) == 0
        for j, bill in enumerate(by):
            assert (r,k,j) == tuple(int(bill[x]) for x in ('rep','batch','group'))
            assert ticks(pre[6]/pre[5]*int(bill['pages'])) == int(bill['pre_ticks'])
            assert ticks(pre[9]*j) == int(bill['post_ticks'])
        for item in ('front','pre','post','free','busy'):
            d[item] = sum(int(x[item+'_ticks']) for x in by)/T
        return d
    return check


def main(cmd, stable):
    check = check_costs()
    z = np.load(old('design-layout-001', 'ranges.npz'))
    n = len(z['heads'])
    offset, count = [z[key].ravel().astype('i8') for key in ('start_slot', 'count')]
    assert n == 111727 and len(offset) == len(count) == 2*n
    image = np.memmap(old('design-layout-001','rows.i32'), '<i4', 'r')
    assert len(image) == 37500000
    rank = np.load(old('host-routegemm-002','ranks.npz'))
    predicted = np.load(old('host-rangescore-001','answers.npz'))
    segments = np.load(old('host-front-001','segments.npz'))
    truth_path = ROOT / C['truth']
    assert fingerprint(truth_path) == C['truth_sha256']
    truth = np.load(truth_path)[256:1280]
    sq = np.load(frozen('sq.npz'))
    passes = []
    for rep in (0, 1):
        p = np.memmap(frozen(f'pages{rep}.u32'), '<u4', 'r')
        d = np.memmap(frozen(f'dest{rep}.u32'), '<u4', 'r')
        assert len(p) == len(d) == 11559448
        emitted = None
        if cmd:
            emitted = np.memmap(cmd / f'commands{rep}.bin', '<u4', 'r').reshape(-1,4)
            assert len(emitted) == len(p)
        pairs = tiles = hits = only = active = pages = useful = ties = max_depth = 0
        wire, owners, answers = [hashlib.sha256() for _ in range(3)]
        costs = []
        for k in range(16):
            b = rep*16+k
            q = slice(k*64, k*64+64)
            ranks = rank[f'p{rep}'][q]
            ids = np.column_stack((ranks[:,:93], ranks[:,:38]+n))
            assert np.all((0<=ids) & (ids<2*n))
            assert np.all(np.diff(np.sort(ids, axis=1), axis=1)>0)
            mask = np.zeros(2*n, '<u8')
            np.bitwise_or.at(mask, ids, np.left_shift(np.uint64(1), np.arange(64,dtype='u8')[:,None]))
            chosen = np.flatnonzero((mask!=0)&(count>0))
            assert np.all(offset[chosen]%4==0)
            size = (count[chosen]+3)//4
            base = np.cumsum(size)-size
            ranges = np.column_stack((offset[chosen]//4, size, chosen, base))
            assert np.array_equal(ranges, segments[f'plain_{b}'])
            total = int(size.sum())
            assert G < total <= 2*G
            landed = np.arange(total)+np.repeat(ranges[:,0]-base,size)
            assert np.all(np.diff(landed)>0)
            physical = image.reshape(-1,4)[landed]
            assert int((physical>=0).sum())==int(count[chosen].sum())
            active += int(count[chosen].sum())
            pairs += int(count[ids].sum())
            useful += int(len(np.unique(physical[physical>=0])))*1024
            owners.update(np.column_stack((chosen.astype('<u8'),mask[chosen])).tobytes())
            keys = predicted[f'plain{b:02}']
            answers.update(keys.tobytes())
            assert keys.shape == (64,10) and np.all(keys[:,1:]>keys[:,:-1])
            for head, answer, seed, gt in zip(ids,keys,rank[f'p{rep}_seed'][q],truth[q],strict=True):
                valid = np.concatenate([image[offset[i]:offset[i]+count[i]] for i in head])
                result = answer.astype('u4')
                assert len(set(result))==10 and np.all(valid>=0)
                by_list = np.isin(result, valid, kind='sort')
                assert np.all(by_list | np.isin(answer,seed))
                only += int((~by_list).sum())
                hits += len(set(result)&set(gt))
            oldsq = np.load(old('host-tilegraph-001',f'sq-{b:02}.npz'))
            num = 0
            for j in (0,1):
                part = sq[f'sq-{b:02}-{j}'].astype('i8')
                assert np.array_equal(part, oldsq[f'plain_{j}_100'])
                a, z = j*G, min(total,(j+1)*G)
                start, width, head, dst = part.T
                hi = dst+width
                ix = np.searchsorted(chosen,head)
                assert np.array_equal(head,chosen[ix])
                assert np.all(width>0) and np.all(start==offset[head]//4+dst-base[ix])
                assert np.all(dst==np.maximum.reduce((np.full(len(ix),a), base[ix], dst-start%100)))
                assert np.all(hi==np.minimum.reduce((np.full(len(ix),z), base[ix]+size[ix], dst+100-start%100)))
                bucket = (start//100)%200
                cell = bucket*256+ix//64
                hist = np.bincount(cell)
                ties += int(hist[hist>1].sum())
                mx = np.bincount(bucket,minlength=200)
                max_depth = max(max_depth,int(mx.max()))
                assert np.array_equal(bucket, np.nonzero(np.arange(mx.max())[:,None]<mx)[1])
                assert np.all(np.diff(cell[np.argsort(bucket,kind='stable')])>=0)
                if stable:
                    within = np.lexsort((dst,ix//64,bucket))
                    use = np.empty_like(within)
                    use[np.argsort(bucket,kind='stable')] = within
                else:
                    use = np.arange(len(part))
                dest = np.arange(z-a)+np.repeat(dst[use]-np.cumsum(width[use])+width[use],width[use])
                assert np.array_equal(np.sort(dest),np.arange(a,z))
                page = landed[dest]
                sl = slice(pages,pages+z-a)
                if not stable:
                    assert np.array_equal(p[sl],page) and np.array_equal(d[sl],dest)
                words = np.empty((len(dest),4),'<u4')
                words[:,0] = (page//16)*64
                words[:,1] = dest
                words[:,2] = 64 | (page%16)
                words[:,3] = 1+2*k+j
                wire.update(words.tobytes())
                if emitted is not None:
                    assert np.array_equal(words,emitted[sl]), (rep,k,j)
                num += len(part)
                pages += len(dest)
            costs.append(check(b,num))
            tiles += num
        assert (pages,tiles,pairs,active,useful,hits,only) == (11559448,242413,49491635,46045303,45773152256,9742,61)
        passes.append(dict(rep=rep,pages=pages,tiles=tiles,pairs=pairs,active=active,useful_bytes=useful,
            original_hits=hits,seed_only=only,max_bucket_depth=max_depth,tied_descriptors=ties,
            expected_sq_sha256=wire.hexdigest(),ownership_sha256=owners.hexdigest(),
            ordered_answers_sha256=answers.hexdigest(),
            original_us_per_B64={i:1000*mean(x[i] for x in costs) for i in costs[0]}))
    print(json.dumps(dict(stable=stable,checked_emitted=bool(cmd),passes=passes,sources=sources),indent=2,sort_keys=True))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('validation requires assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--commands',type=Path)
    p.add_argument('--stable',action='store_true')
    a = p.parse_args()
    main(a.commands,a.stable)
