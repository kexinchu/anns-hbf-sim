"""E057 BANG B160/W1, private page directories, E052 per-stage calibration."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


B, N = 160, 1024
REF = 'bang_pq128_l077'
E55 = Path('experiments/E055_recall-h200/results/bang-001/raw')
E52 = Path('experiments/E052_bang-b160/results')
VERIFIED = {}


def check(p, expected=None):
    p = Path(p)
    if expected is None:
        run = next(f for f in p.parents if (f/'run.json').exists())
        meta = json.loads((run/'run.json').read_text())
        assert meta['status'] == 'completed'
        expected = meta['raw_sha256'][str(p)]
    with p.open('rb') as src:
        actual = hashlib.file_digest(src, 'sha256').hexdigest()
    assert actual == expected, p
    VERIFIED[str(p)] = actual
    return p


def load(p):
    with np.load(check(p), allow_pickle=False) as z:
        return dict(z)


def recover(f, gt, queries):
    """Recover every B4 parent publication, including cache-only rows."""
    old = load(f)
    path = Path(str(old['source_trace']))
    trace = load(path)
    assert VERIFIED[str(path)] == str(old['source_sha'])
    source = json.loads(str(trace['sources_sha256']))
    assert source['gt_256_to_1279_c_order'] == hashlib.sha256(gt.tobytes()).hexdigest()
    assert source['query_1024_c_order'] == hashlib.sha256(queries.tobytes()).hexdigest()

    def get(suffix):
        key, = [k for k in source if k.endswith('.'+suffix)]
        return check(key, source[key])

    assert get('queries').read_bytes()[8:] == queries.tobytes()
    info = json.loads(get('summary.json').read_text())
    assert info['setting'] == str(old['config']) == str(trace['config'])
    assert info['exact_fp64_max_excess'] == 0 and info['batch'] == 4
    pq, length = info['pq_bytes'], info['L']
    assert f.stem == f'bang_pq{pq}_l{length:03d}'
    ids = np.fromfile(get('ids'), '<u8').reshape(N, 10)
    assert np.array_equal(ids, old['answers']) and np.all(ids < 30_000_000)
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    hits = (ids[:, :, None] == gt[:, None, :]).any(2).sum(1)
    assert np.array_equal(hits, old['hits'])
    assert hits.sum()/10240 == float(old['recall']) == float(trace['recall']) == info['recall']

    windows = np.fromfile(get('spans'), '<i8').reshape(N//4, 2)
    waves = np.fromfile(get('cuts'), '<i8').reshape(-1, 7)
    ready, sorted_at, resume = waves[:, :3].T
    assert np.all(ready <= sorted_at) and np.all(sorted_at <= resume)
    assert np.all(resume[:-1] <= ready[1:]) and np.all(windows[:-1, 1] <= windows[1:, 0])
    group = np.searchsorted(windows[:, 1], ready, side='right')
    assert np.array_equal(np.unique(group), np.arange(N//4))
    assert np.all(windows[group, 0] <= ready) and np.all(resume <= windows[group, 1])
    begin = np.r_[True, np.diff(group) > 0]
    end = np.r_[np.diff(group) > 0, True]
    step = np.arange(len(group)) - np.flatnonzero(begin)[group]
    # Non-fixture wall time in E046, including the entire sort. Transfer
    # five within-stage *ratios*, never the absolute B4 service time.
    pre = (ready - np.where(begin, windows[group, 0], np.roll(resume, 1))) / 1000.
    sort = (sorted_at - ready) / 1000.
    final = (windows[:, 1] - resume[end]) / 1000.
    expected = trace['base_us'] + np.bincount(trace['batch'], weights=trace['overlap_us'])
    np.testing.assert_allclose(np.bincount(group, weights=pre+sort)+final, expected, rtol=0, atol=1e-7)
    means = np.array([pre[begin].mean(), pre[step == 1].mean(), pre[step >= 2].mean(),
                      sort[~begin].mean(), final.mean()])
    assert np.all(means > 0)
    nodes = np.full((N, int(step.max())+1), -1, dtype='<i4')
    assert waves[:, 3:].min() >= -1 and waves[:, 3:].max() < 30_000_000
    nodes[4*group[:, None]+np.arange(4), step[:, None]] = waves[:, 3:]
    assert nodes.shape[1] < length+50 <= 256
    assert np.all(nodes[:, 0] == 143640)
    assert not np.any((nodes[:, 1:] >= 0) & (nodes[:, :-1] < 0))
    assert (nodes[:, None, :] == ids[:, :, None].astype('i8')).any(2).all()
    return dict(pq=pq, length=length, nodes=nodes, answers=ids, hits=hits, means=means,
                config=info['setting'], source=str(path), observed=info['observed_gpu_used_bytes'])


def batchify(nodes):
    """L0 is first-use per query, emitted by increasing lane in each wave."""
    pages, counts, batch, useful = [], [], [], []
    for j, start in enumerate(range(0, N, B)):
        part = nodes[start:start+B].T
        part = part[(part >= 0).any(1)]
        row, col = np.nonzero(part >= 0)
        parent = part[row, col]
        address = parent // 3
        # Private hash tables are reset at every batch. Hardware sharing is
        # left to SG3. Do not collapse the common entry across queries.
        key = col*10_000_000 + address
        _, first = np.unique(key, return_index=True)
        first.sort()
        # All 35 frozen traces have no repeated page within an individual
        # query. Reject new input with hits before using counts for HBM work.
        assert np.array_equal(first, np.arange(len(row)))
        pages.append(address[first])
        count = np.bincount(row[first], minlength=len(part))
        assert count.min() > 0 and count.max() == len(nodes[start:start+B])
        counts.append(count)
        batch.append(np.full(len(part), j, dtype='<i4'))
        useful.append(len(np.unique(parent))*1024)
    flat = np.concatenate(pages).astype('<u4')
    cuts = np.r_[0, np.cumsum(np.concatenate(counts), dtype='<i8')]
    assert len(flat) == cuts[-1] == (nodes >= 0).sum()
    return dict(pages=flat, cuts=cuts, batch=np.concatenate(batch),
                useful_bytes=np.array(useful, dtype='<i8'))


def positions(old, new):
    """E047 align() preserves initialization, seed and terminal wave."""
    assert min(old, new) >= 4
    return np.r_[0, 1, np.rint(np.linspace(2, old-2, new-3)).astype(int), old-1]


def price(stream, pq, ratio, app, ref):
    """Apply E047 HBM floors independently to serialized stages."""
    b = stream['batch']
    counts = np.diff(stream['cuts'])
    pre, post, planner = [], [], []
    for j in range(7):
        active = counts[b == j]
        width, n = min(B, N-B*j), len(active)
        idx = np.flatnonzero(app['batch'] == j)
        src = idx[positions(len(idx), n)]
        assert np.array_equal(app['batch'], ref['batch'])
        plan = ref['planner_us'][src]
        assert np.ptp(plan) == 0
        planner.append(plan)
        # E047 traffic, replacing 128-byte PQ by the actual code length.
        traffic = np.zeros((3, n), np.float64)
        traffic[0, 0] = width*(pq*256*4 + 399888 + 8 + 4 + 4 + 65*4) + 4
        scan = active*(1284 + 512*4 + 65*4 + 65*pq)
        traffic[0, 1:] = scan[:-1]
        traffic[0, 1] += width*(pq*256*4 + 512*4) + 256*512*4
        traffic[2, -1] = scan[-1] + active.sum()*512*4
        scale = np.ones_like(traffic)
        scale[0, 0], scale[0, 1], scale[0, 2:] = ratio[:3]
        scale[1, 1:] = ratio[3]
        scale[2, -1] = ratio[4]
        costs = []
        for i, stage in enumerate(('pre', 'overlap', 'post')):
            target = app[stage+'_us'][src] * scale[i]
            host = app[stage+'_host_us'][src] * scale[i]
            costs.append(np.maximum(target, host + traffic[i]/4.8e6))
        pre.append(costs[0]+plan)
        post.append(costs[2]+costs[1])
    return dict(pre_us=np.concatenate(pre), post_us=np.concatenate(post),
                planner_us=np.concatenate(planner))


def capacity(d, stream, calibration):
    pq, length = d['pq'], d['length']
    shared = (calibration['pq_and_pivots'] + calibration['runtime_and_slack']
              + (pq-128)*(30_000_000+4))
    # The per-query LUT is 256 floats per code byte. One 9-byte worklist
    # element, plus an FP32 vector and four 4-byte fields per expansion.
    lane = calibration['private_per_lane'] + (pq-128)*256*4 + (length-77)*(9+512*4+16)
    assert shared + 4*lane + 5 >= d['observed']
    peak = int(np.bincount(stream['batch'], weights=np.diff(stream['cuts'])).max())
    planner = B*256*8 + 4 + len(stream['batch'])*(3*B*4+4)
    return dict(shared_bytes=shared, private_bytes=B*lane+5+peak*4112+planner,
                planner_bytes=planner, private_per_lane=lane, peak_batch_pages=peak)


def main(out):
    gt = np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    queries = np.load('build/laion-ivf/graph-v1/query.npy')[:1024]
    ref = load(E52/'online-001/raw/traces/bang_b160_L0.npz')
    app = load(E52/'app-001/raw/traces/bang_b160.npz')
    cal = json.loads(check(E52/'app-001/raw/inputs.json').read_text())
    assert ref['level'] == 'L0' and ref['B'] == B
    points = {p.stem: recover(p, gt, queries) for p in sorted(E55.glob('bang_pq*.npz'))}
    assert len(points) == 35
    rows = []
    for point, d in points.items():
        s = batchify(d['nodes'])
        ratio = d['means'] / points[REF]['means']
        primary = price(s, d['pq'], ratio, app, ref)
        fixed = price(s, d['pq'], np.ones(5), app, ref)
        alt = np.bincount(s['batch'], weights=fixed['pre_us']+fixed['post_us'])
        data = dict(**s, **primary, **capacity(d, s, cal), point=point, B=B, level='L0',
                    method='bang', config=d['config'], recall=d['hits'].sum()/10240,
                    answers=d['answers'], hits=d['hits'], e046=d['source'], e055=str(E55/(point+'.npz')),
                    b4_stage_means_us=d['means'], stage_ratios=ratio, fixed_stage_batch_us=alt)
        app_us = (data['pre_us']+data['post_us']).sum()
        if point == REF:
            for key in ref:
                if key in ('sync_batch_us', 'raw_batch_us'):
                    continue
                np.testing.assert_array_equal(data[key], ref[key], err_msg=key)
            assert data['hits'].sum() == 9737 and len(data['pages']) == 90160
            assert np.isclose(app_us, 34944.35749404664, rtol=0, atol=1e-8)
            print('E052 L0 exact agreement', point, flush=True)
        vram = data['shared_bytes']+data['private_bytes']+32*np.diff(data['cuts']).max()
        np.savez(out/f'{point}_b{B}.npz', **data)
        row = dict(point=point, hits=int(data['hits'].sum()), pages=len(s['pages']), waves=len(s['batch']),
                   bytes=int(vram), app_us=app_us, planner_us=data['planner_us'].sum(),
                   fixed_stage_us=alt.sum(), **dict(zip(('init', 'seed', 'advance', 'sort', 'final'), ratio)))
        print(row, flush=True)
        rows.append(row)
    with (out/'summary.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out/'verified.json').write_text(json.dumps(VERIFIED, indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
