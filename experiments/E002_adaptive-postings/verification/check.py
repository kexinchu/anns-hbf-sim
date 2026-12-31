"""T006 independent audit of T003. Run from repo root in a clean Python process."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import json
import subprocess
import sys

import numpy as np

EXP = Path('experiments/E002_adaptive-postings')
POST = Path('build/tier30/spann')
PREFIX = EXP / 'results/prefix-001/raw'
MEDIA = EXP / 'results/media-001/raw'
ANALYSIS = EXP / 'analysis/prefix-001'
REPORT = {'executions': [], 'policy_stats': {}}


def sha(file):
    h = hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_sources():
    hashes = {}
    for raw in (PREFIX, MEDIA):
        run = json.loads((raw.parent / 'run.json').read_text())
        assert run['status'] == 'completed' and run['exit_code'] == 0
        for path, expected in run['source_versions'].items():
            if path in ('base', 'SPTAG'):
                repo = '.' if path == 'base' else 'build/tier-frontier/upstream/SPANN-2022'
                value = subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()
            else:
                value = sha(Path(path))
            assert value == expected, path
            hashes[path] = value
        for path, data in json.loads(Path(run['dataset']['manifest']).read_text()).items():
            if path not in hashes:
                hashes[path] = sha(Path(path))
            assert hashes[path] == data['sha256'] and Path(path).stat().st_size == data['bytes']
    REPORT['source_and_input_checks'] = len(hashes)
    a = np.load('build/laion-ivf/graph-v1/query.npy')[:1024]
    b = np.load('build/laion-ivf/data/query.npy')[128:384]
    assert not {i.tobytes() for i in a}.intersection(j.tobytes() for j in b)


def rerun_prefix(work):
    cmd = ['.venv/bin/python', '-B', str(EXP / 'code/prefix.py'), str(work)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    REPORT['executions'].append({'command':cmd,'rc':proc.returncode,'stdout':proc.stdout})
    assert not proc.returncode, proc.stderr
    assert (work / 'frozen.json').read_bytes() == (PREFIX / 'frozen.json').read_bytes()
    count = 0
    for width in [64,96]:
        with np.load(work / f'p{width}.npz') as new, np.load(PREFIX / f'p{width}.npz') as saved:
            assert set(new.files) == set(saved.files)
            for field in new.files:
                np.testing.assert_array_equal(new[field], saved[field])
                count += 1
    REPORT['identical_arrays'] = count


def owners_from_posting_ids(gt, directory):
    # Read retained global posting IDs directly. No gt_final membership or
    # original evaluator helper is involved in the following reconstruction.
    seek = np.zeros(30_000_000, dtype=bool)
    seek[gt.ravel()] = True
    src = POST / 'posting_ids.i32'
    ids = np.memmap(src, mode='r', dtype='<i4')
    assert len(ids) == directory['record_offsets'][-1]
    owners = {int(v):set() for v in gt.ravel()}
    for i in range(0, len(ids), 2**20):
        region = ids[i:i+2**20]
        found = np.flatnonzero(seek[region])
        heads = np.searchsorted(directory['record_offsets'][1:], i + found, side='right')
        for v, h in zip(region[found], heads):
            owners[int(v)].add(int(h))
    REPORT['posting_ids_sha256'] = sha(src)
    REPORT['posting_occurrences'] = len(ids)
    return owners


def check_routes(width, truth, owners, directory, reference):
    archive = np.load(POST / f'staged/p{width}.npz')
    record = np.load(PREFIX / f'p{width}.npz')
    heads, active = archive['selected_heads'], archive['active']
    first = np.full((len(heads), 10), width + 1)
    for q, row in enumerate(heads):
        h = set(directory_heads[row[:10]])
        positions = {int(idx):r for r, idx in enumerate(row, start=1) if active[q, r-1]}
        for j, v in enumerate(truth[q % len(truth)]):
            first[q,j] = 0 if v in h else min([positions.get(p, width+1) for p in owners[v]],
                                              default=width+1)
    np.testing.assert_array_equal(first, np.concatenate([record['first_0'], record['first_1']]))
    full = (np.tile(truth,(2,1))[:,:,None] == archive['answers'][:,None,:]).any(2)
    np.testing.assert_array_equal(first <= width, full)
    fixed = next(p for p in range(width+1) if (first <= p).mean() >= .95)
    baseline = f'fixed_{fixed}'
    stats = {}
    names = [baseline, 'price_0.953', 'cap_0.953', 'oracle', f'fixed_{width}']
    for name in names:
        budget = record[name+'_depth'].ravel()
        hits = (first <= budget[:,None]).sum(1)
        np.testing.assert_array_equal(hits, record[name+'_hits'].ravel())
        counts = []
        for group in range(512):
            unique = set()
            for q in range(4*group,4*group+4):
                unique.update(int(h) for i,h in enumerate(heads[q,:budget[q]]) if active[q,i])
            begins, ends = directory['offsets'][list(unique)], directory['offsets'][np.array(list(unique), dtype=int)+1]
            counts.append(int((ends-begins).sum()))
            if width == 64 and group in (0,63,127,195,255,256,377,511) and name != 'cap_0.953':
                pages = np.concatenate([np.arange(i,j,dtype='i4') for i,j in sorted(zip(begins,ends))])
                tr = reference.prepare([[0.]], [[None]], [[pages]])
                us = reference.isolate(tr,prefetch=False)['service_ms'][0] * 1000
                expected = archived_wait[name, group]
                assert len(pages) == expected[0] and abs(us-expected[1]) < 1e-9
                REPORT['stream30_samples'] += 1
        np.testing.assert_array_equal(counts, record[name+'_pages'].ravel())
        stats[name] = dict(coverage=hits.mean()/10, pages_q=np.sum(counts)/2048)
    stats['saving'] = float(1 - stats['price_0.953']['pages_q']/stats[baseline]['pages_q'])
    rows = list(csv.DictReader((ANALYSIS / 'summary.csv').open()))
    for row in rows:
        if int(row['width']) == width:
            name = row['method']
            assert np.isclose(float(row['recall']),stats[name]['coverage'])
            assert np.isclose(float(row['pages_q']),stats[name]['pages_q'])
    REPORT['policy_stats'][str(width)] = stats
    primary_hits = record['price_0.953_hits'].reshape(2,256,4).mean((0,2))/10
    fixed_hits = record[baseline+'_hits'].reshape(2,256,4).mean((0,2))/10
    a = record['price_0.953_pages'].mean(0)
    b = record[baseline+'_pages'].mean(0)
    which = np.random.default_rng(26002).integers(0,256,size=(2000,256))
    vals = (primary_hits[which].mean(1), (primary_hits-fixed_hits)[which].mean(1),
            1-a[which].sum(1)/b[which].sum(1))
    intervals = json.loads((ANALYSIS/'bootstrap.json').read_text())
    saved = next(v for v in intervals if v['width']==width)
    for x, field in zip(vals, ('recall_ci','recall_diff_ci','savings_ci')):
        np.testing.assert_allclose(np.percentile(x,[2.5,97.5]),saved[field],atol=1e-12,rtol=0)
    stats['bootstrap'] = saved


def check_media():
    checks = json.loads((MEDIA/'checks.json').read_text())
    series = {}
    for name, row in checks['wait_us'].items():
        x = np.array([archived_wait[name,i][1] for i in range(512)])
        np.testing.assert_allclose([x.mean(),*np.percentile(x,[95,99])], [row[k] for k in ('mean','p95','p99')])
        series[name] = x.reshape(2,-1).mean(0)
    delta = series['fixed_34'] - series['price_0.953']
    assert np.isclose(delta.mean(), checks['average_saving_us'])
    assert (delta < 0).sum() == checks['slower_batches_pooled_repeats']
    REPORT['media_saving_us'] = float(delta.mean())
    REPORT['more_wait_count'] = int((delta < 0).sum())


if __name__ == '__main__':
    verify_sources()
    truth = np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    directory = dict(np.load(POST/'directory.npz'))
    directory_heads = directory['heads']
    owners = owners_from_posting_ids(truth,directory)
    archived_wait = {(r['policy'],256*int(r['repeat'])+int(r['batch'])):(int(r['pages']),float(r['wait_us']))
                     for r in csv.DictReader((MEDIA/'batches.csv').open())}
    assert len(archived_wait) == 2048
    check_media()
    REPORT['stream30_samples'] = 0
    with TemporaryDirectory(dir=EXP/'verification') as tmp:
        rerun_prefix(Path(tmp))
        sys.path.insert(0,"experiments/laion-ivf-rabitq/scale256/stream30")
        import media
        media.BUILD = Path(tmp) / 'controller'
        for width in (64,96):
            check_routes(width,truth,owners,directory,media)
    print(json.dumps(REPORT,indent=2,ensure_ascii=False))
