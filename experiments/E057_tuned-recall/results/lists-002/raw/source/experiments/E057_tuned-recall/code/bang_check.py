"""Scalar inspection of L0 traces, E052 replay parity and price sensitivity."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np


E = Path('experiments/E057_tuned-recall/results')
OLD = Path('experiments/E052_bang-b160/results/clock-001/raw')


def verified(p):
    archive = next(d for d in p.parents if (d/'run.json').exists())
    record = json.loads((archive/'run.json').read_text())
    assert record['status'] == 'completed'
    with p.open('rb') as fp:
        assert hashlib.file_digest(fp, 'sha256').hexdigest() == record['raw_sha256'][str(p)]
    return p


def inspect(z):
    """Walk unfiltered B4 cut streams one query at a time, then zip by step."""
    with np.load(verified(Path(str(z['e046'])))) as a:
        hashes = json.loads(str(a['sources_sha256']))

    def read(suffix, dtype):
        name, = [k for k in hashes if k.endswith('.'+suffix)]
        payload = Path(name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == hashes[name]
        return np.frombuffer(payload, dtype=dtype)

    spans = read('spans', '<i8').reshape(256, 2)
    waves = iter(read('cuts', '<i8').reshape(-1, 7).tolist())
    row = next(waves)
    sequences = []
    for begin, end in spans:
        lanes = [[] for _ in range(4)]
        while row and row[0] < end:
            assert row[0] >= begin and row[2] <= end
            for seq, x in zip(lanes, row[3:]):
                if x != -1:
                    seq.append(x)
            row = next(waves, None)
        sequences.extend(lanes)
    assert row is None
    ids = read('ids', '<u8').reshape(1024, 10)
    truth = np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    assert np.array_equal(ids, z['answers'])
    hits = [len(set(a).intersection(b)) for a, b in zip(ids, truth)]
    assert np.array_equal(hits, z['hits'])
    assert all(set(chosen).issubset(set(seq)) for chosen, seq in zip(ids, sequences))
    pages, batch, ends = z['pages'], z['batch'], z['cuts']
    k = 0
    for j in range(7):
        part = sequences[160*j:160*(j+1)]
        assert len(set(itertools.chain.from_iterable(part)))*1024 == z['useful_bytes'][j]
        seen = [set() for _ in part]
        for step in itertools.zip_longest(*part):
            expected = []
            for visited, node in zip(seen, step):
                if node is not None and node//3 not in visited:
                    visited.add(node//3)
                    expected.append(node//3)
            if expected:
                assert batch[k] == j and pages[ends[k]:ends[k+1]].tolist() == expected
                k += 1
    assert k == len(batch) and ends[k] == len(pages)
    return sum(hits)


def main(out):
    rows = []
    for p in sorted((E/'clock-b-01/raw').glob('bang_*.meta.json')):
        m = json.loads(verified(p).read_text())
        log = verified(p.with_name(p.name.replace('.meta.json', '.json')))
        data = json.loads(log.read_text())
        record = verified(Path(m['input']))
        with np.load(record) as z:
            assert record.name == m['point']+'_b160.npz'
            hits = inspect(z)
            assert hits == m['hits10']
            assert m['bytes'] <= 7*2**30 and m['w'] == 1 and m['b'] == 160
            assert data['pages'] == len(z['pages']) == m['pages']
            assert data['pages'] == data['sense']+data['hits']
            if m['point'] == 'bang_pq128_l077':
                old = json.loads(verified(OLD/'bang_b160_L0.meta.json').read_text())
                assert old['packed'] == m['packed_sha'] and old['table_sha'] == m['table_sha']
                assert verified(OLD/'bang_b160_L0.json').read_bytes() == log.read_bytes()
                print('E052 anchor exact SG3 output and input hashes', flush=True)
            sizes = [160]*6 + [64]
            times = np.diff(data['batches'], axis=1).ravel()/3e6
            app = np.bincount(z['batch'], weights=z['pre_us']+z['post_us'])
            assert np.isclose(np.average(times, weights=sizes)/1000, m['mean_ms'])
            assert np.isclose(1024e6/times.sum(), m['qps'])
            # Accounting sensitivity only. Hold service and queue timings fixed.
            alternative = times-app+z['fixed_stage_batch_us']
            rows.append(dict(point=m['point'], hits=hits, bytes=m['bytes'], pages=m['pages'],
                             rounds=m['rounds'], qps=m['qps'], mean_ms=m['mean_ms'],
                             alt_qps=1024e6/alternative.sum(),
                             alt_mean_ms=np.average(alternative, weights=sizes)/1000))
    assert len(rows) == 35
    with (out/'check.csv').open('x') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for prefix in ('', 'alt_'):
        ok = [r for r in rows if r[prefix+'mean_ms'] <= 10.]
        winner = max((r for r in ok if r['hits'] >= 9728), key=lambda r: r[prefix+'qps'])
        print(prefix or 'primary', len(ok), 'pass,', len(set(r['hits'] for r in ok)),
              'unique,', winner['point'], winner[prefix+'qps'], 'qps')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
