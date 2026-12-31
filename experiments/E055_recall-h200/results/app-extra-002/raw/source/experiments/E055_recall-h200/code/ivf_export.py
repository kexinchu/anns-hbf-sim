"""T204: export E046 replay #0 with E050 serialized B4 GPU stage accounting."""
import csv
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np


E = Path('experiments/E055_recall-h200')
R46 = Path('experiments/E046_motivation-sg3/results')
R47 = Path('experiments/E047_h200-comparison/results')
R50 = Path('experiments/E050_serial-sharing/results')
PROBES = (160, 180, 220, 275, 320, 350, 420, 480, 600)
N, B = 1024, 4
NB = N // B
INPUTS = {}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@lru_cache(None)
def registry(run):
    m = json.loads((run / 'run.json').read_text())
    assert m['status'] == 'completed'
    return m['raw_sha256']


def read(path):
    path = Path(path)
    if str(path) not in INPUTS:
        with path.open('rb') as source:
            key = hashlib.file_digest(source, 'sha256').hexdigest()
        if 'results' in path.parts:
            run = next(d for d in path.parents if (d / 'run.json').is_file())
            assert registry(run)[str(path)] == key, path
        INPUTS[str(path)] = key
    return path


def archive(path):
    with np.load(read(path), allow_pickle=False) as data:
        return dict(data)


def save_table(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace_path(method, p):
    run = 'ivf-001' if p in (160, 180, 320, 350, 480) else 'ivf-extra-001'
    return R46 / run / 'raw/traces' / f'{method}_p{p}_r0.npz'


def inputs():
    read(E / 'configs/ivf.md')
    manifest = json.loads(read('experiments/laion-ivf-rabitq/tier-frontier/figure/manifest.json').read_text())
    gt = np.load(read('build/laion-ivf/scale/data/30m.gt.npy'))[256:1280, :10]
    q = np.load(read('build/laion-ivf/graph-v1/query.npy'))[:N]
    assert digest(q) == manifest['query']['sha256']
    assert digest(gt) == manifest['exact_top10_30m']['sha256']
    assert q.shape == (N, 512) and gt.shape == (N, 10)
    assert np.all(np.diff(np.sort(gt, axis=1), axis=1) > 0)
    with read(R47 / 'ivf-trace-001/raw/calibration.csv').open() as f:
        row, = [r for r in csv.DictReader(f) if r['B'] == '4' and r['stage'] == 'short']
    short = float(row['target_us'])
    assert float(row['host_us']) == 0
    # Worst B4 byte floor for any p in this sweep under the E047 short-code cost model.
    with np.load(read('build/tier-frontier/rummy/30m.index.npz')) as f:
        sizes = np.sort(f['sizes'].astype(np.int64))
    assert sizes.sum() == 30_000_000 and len(sizes) == 30720
    floor = (B * 72 * sizes[-max(PROBES):].sum() + len(sizes) * 512 * 4) / 4.8e6
    return q, gt, short, floor


def anchor(method, short):
    stem = method + '_b4_L1'
    d = archive(R50 / 'ivf-trace-001/raw/traces' / (stem + '.npz'))
    meta = json.loads(read(R50 / 'clock-ivf-001/raw' / (stem + '.meta.json')).read_text())
    nr = 2 if method == 'ivf' else 4
    assert np.array_equal(d['batch'], np.repeat(np.arange(NB), nr))
    a = (d['pre_us'] - d['planner_us']).reshape(NB, nr)
    np.testing.assert_allclose(a[:, 0], short, rtol=0, atol=1e-9)
    assert (a[:, 1:] == 0).all()
    return d, meta


def load_point(method, p, gt):
    width, stop = (256, 256) if method == 'ivf' else (32, 96)
    nr = 1 + stop // width
    trace = trace_path(method, p)
    f = archive(trace)
    assert str(f['config']) == f'nprobe={p}' and str(f['method']) == method and int(f['repeat']) == 0
    raw = read(str(f['source']))
    assert INPUTS[str(raw)] == str(f['source_sha256'])
    a = archive(raw)
    assert a['peak_gib'] <= 7 and a['duplicates'] == 0 and np.all(a['scanned'][:N] == stop)
    ids, answers = a['candidates'][:N], a['answers'][:N]
    assert ids.shape == (N, 256) and answers.shape == (N, 10)
    assert ids.min() >= 0 and ids.max() < 30_000_000 and digest(ids) == str(f['candidates_sha256'])
    for data in (ids, answers):
        assert (np.diff(np.sort(data, axis=1), axis=1) > 0).all()
    assert (answers[:, :, None] == ids[:, None, :stop]).any(2).all()
    hits = (answers[:, :, None] == gt[:, None, :]).any(2).sum(1)
    recall = int(hits.sum()) / (N * 10)
    assert abs(recall - float(f['recall'])) < 1e-12
    assert np.array_equal(f['stage_us'], a['gpu_sw_ms'][:NB] * 1000)
    assert np.all(f['overlap_us'] == 0)
    lengths = np.diff(a['offsets'][:NB * (nr + 1) + 1]).reshape(NB, nr + 1)
    assert (lengths[:, -1] == 0).all() and (lengths[:, :-1] > 0).all()
    cuts = np.r_[0, np.cumsum(lengths[:, :-1].ravel(), dtype='i8')]
    pages = f['pages']
    assert np.array_equal(cuts, f['cuts']) and np.array_equal(pages, a['pages'][:cuts[-1]])
    assert np.array_equal(f['batch'], np.repeat(np.arange(NB), nr))
    cold, useful = [], []
    for j, block in enumerate(ids.reshape(NB, B, 256)):
        k = j * nr
        cp = pages[cuts[k]:cuts[k + 1]].astype('i8')
        assert cp[0] >= 7_500_000 + 6_500_000 // 8 and cp[-1] < 11_250_000 and (np.diff(cp) > 0).all()
        assert np.isin(block[block >= 6_500_000] // 8 + 7_500_000, cp).all()
        cold.append(digest(cp))
        seen = np.empty(0, 'i8')
        for r in range(1, nr):
            selected = np.unique(block[:, width * (r - 1):width * r] // 4)
            fresh = np.setdiff1d(selected, seen, assume_unique=True)
            assert np.array_equal(pages[cuts[k+r]:cuts[k+r+1]], fresh)
            seen = np.concatenate([seen, fresh])
        useful.append(np.unique(block[:, :stop]).size * 1024)
    assert np.array_equal(f['useful_raw_bytes'], useful)
    return f, ids, answers, hits, recall, lengths[:, :-1], cold


def main(out):
    q, gt, short, floor = inputs()
    anchors = {m: anchor(m, short) for m in ('ivf', 'fusion')}
    stage0 = {}
    for p in PROBES:
        with np.load(read(trace_path('ivf', p))) as f:
            stage0[p] = f['stage_us'][:, 0]
    ref = np.median(stage0[350])
    summary, stages = [], []
    for p in PROBES:
        med = np.median(stage0[p])
        scan = short * (med / ref)
        delta = short + (med - ref) * 14.56128 / 67
        linear = short * (p / 350)
        lo, hi = min(scan, delta, linear), max(scan, delta, linear)
        assert lo >= floor
        for method in ('ivf', 'fusion'):
            d, meta = anchors[method]
            f, ids, answers, hits, recall, n, cold = load_point(method, p, gt)
            if method == 'ivf':
                pair = (ids, answers, cold)
            else:
                assert np.array_equal(pair[0], ids) and np.array_equal(pair[1], answers) and pair[2] == cold
            assert np.array_equal(stage0[p], f['stage_us'][:, 0])
            nr = n.shape[1]
            pre = d['pre_us'].copy()
            pre[::nr] += scan - short
            post = d['post_us']
            app = pre.sum() + post.sum()
            landing = int(max(n[:, 0].max(), n[:, 1:].sum(1).max()))
            private = int(d['private_bytes']) + max(0, landing - int(d['landing_pages'])) * 4096
            shared = int(d['shared_bytes'])
            peak = shared + private + int(n.max()) * 32
            assert peak <= 7 * 2**30
            if p == 350:
                for k in ('pages', 'cuts', 'batch'):
                    assert np.array_equal(f[k], d[k])
                for x, k in ((pre, 'pre_us'), (answers, 'answers'), (hits, 'hits')):
                    assert np.array_equal(x, d[k])
                assert recall == float(d['recall']) and peak == meta['vram']
                assert int(n.sum()) == meta['npages'] and abs(app - meta['app_us']) < 1e-8
                assert abs(d['planner_us'].sum() - meta['planner_us']) < 1e-8
            name = f'{method}_p{p}'
            with (out / (name + '.npz')).open('xb') as handle:
                np.savez(handle, method=method, config=f'nprobe={p}', recall=recall, shared_bytes=shared,
                         private_bytes=private, cuts=f['cuts'].astype('i8'), batch=f['batch'].astype('i4'),
                         pages=f['pages'].astype('u4'), pre_us=pre, post_us=post, planner_us=d['planner_us'],
                         answers=answers, hits=hits, candidates=ids, useful_bytes=f['useful_raw_bytes'].astype('i8'),
                         query_sha256=digest(q), gt_sha256=digest(gt), archive=str(trace_path(method, p)),
                         source=f['source'], short_us=scan, short_min_us=lo, short_max_us=hi)
            summary.append(dict(name=name, hits=int(hits.sum()), recall=recall, rounds=nr,
                cold_pages=int(n[:, 0].sum()), vector_pages=int(n[:, 1:].sum()), landing_pages=landing,
                shared_bytes=shared, private_bytes=private, vram_with_queues=peak, stage0_median_us=med,
                short_us=scan, short_delta_us=delta, short_linear_us=linear, short_floor_upper_us=floor,
                app_total_us=app, app_min_us=app+NB*(lo-scan), app_max_us=app+NB*(hi-scan),
                planner_total_us=d['planner_us'].sum(), archive=str(trace_path(method, p)), source=str(f['source'])))
            for j in range(nr):
                stages.append(dict(name=name, phase=j, mean_pre_us=pre[j::nr].mean(),
                    mean_planner_us=d['planner_us'][j::nr].mean(), mean_post_us=post[j::nr].mean(),
                    pages=int(n[:, j].sum()), E050_anchor=meta['source']))
            print(name, int(hits.sum()), round(app, 6), peak, flush=True)
    save_table(out / 'points.csv', summary)
    save_table(out / 'stages.csv', stages)
    (out / 'inputs.json').write_text(json.dumps(dict(query_sha256=digest(q), gt_sha256=digest(gt),
        numpy=np.__version__, files=INPUTS), indent=2) + '\n')
    print('PASS 18 traces, 1024 queries each, E050 p350 anchors checked.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
