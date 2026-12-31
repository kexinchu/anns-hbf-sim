"""Verify the FP16 source by full digest, and all 32 exported B4 prefixes."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit(out):
    result = Path('experiments/E055_recall-h200/results')
    canonical = Path('experiments/E025_shared-page/results/index-001/run.json')
    meta = json.loads(canonical.read_text())
    assert meta['status'] == 'completed'
    filename, size, modified = meta['dataset']['db']
    assert filename == 'build/laion-ivf/scale/data/30m.f16'
    assert Path(filename).stat().st_mtime_ns == modified
    mirror = Path('/data/laion-strict256/30m.f16')
    saved = json.loads((result/'cagra-002/raw/inputs.json').read_text())[str(mirror)]
    assert mirror.stat().st_mtime_ns == saved['mtime_ns']
    assert size == saved['size'] == mirror.stat().st_size == 30_720_000_000
    value = digest(mirror)
    assert mirror.stat().st_mtime_ns == saved['mtime_ns']
    assert value == meta['dataset']['sha256'][filename], value
    report = dict(canonical_receipt=str(canonical), receipt_sha256=digest(canonical),
                  path=str(mirror), byte_count=size, sha256=value)
    print(report, flush=True)
    inputs = {}
    for run, expected in [('cagra-003', 14), ('dense-001', 18)]:
        md = json.loads((result/run/'run.json').read_text())
        assert md['status'] == 'completed'
        files = sorted((result/run/'raw').glob('cagra_i*.npz'))
        assert len(files) == expected
        for f in files:
            assert digest(f) == md['raw_sha256'][str(f)]
            assert f.stem not in inputs
            inputs[f.stem] = f
    with np.load(inputs['cagra_i128']) as z:
        group = z['by_query']
        pages = z['pages']
        counts = np.diff(z['cuts']).reshape(256, 257)
        starts = z['cuts'][::257]
    for start, end in zip(starts[:-1], starts[1:]):
        assert len(np.unique(pages[start:end])) == end-start
    # Check each read was issued in a stage of its own type.
    assert np.array_equal((pages >= 7_500_000),
                          np.repeat(np.tile(np.arange(257) % 2 == 1, 256), counts.ravel()))
    assert pages.max() < 9_375_000
    gt = np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    points = {}
    for key, path in sorted(inputs.items()):
        with np.load(path) as z:
            iters = int(z['iteration_cap'])
            n = iters * 2 + 1
            assert key == f'cagra_i{iters:03d}'
            assert np.array_equal(z['by_query'], group[:, :n])
            assert np.array_equal(z['batch'], np.repeat(np.arange(256), n))
            assert np.array_equal(z['stage'], np.tile(np.arange(n), 256))
            assert np.array_equal(np.diff(z['cuts']), counts[:, :n].ravel())
            assert np.array_equal(z['vectors']+z['parents'], group[:, :n].sum(2).ravel())
            assert np.array_equal(z['max_vectors']+z['max_parents'], group[:, :n].max(2).ravel())
            p = z['pages']
            offsets = z['cuts'][::n]
            for j, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
                assert np.array_equal(p[a:b], pages[starts[j]:starts[j]+b-a])
            hits = [len(set(x).intersection(y)) for x, y in zip(z['answers'], gt)]
            assert np.array_equal(hits, z['hits'])
            assert sum(hits) / 10_240 == float(z['recall'])
            points[key] = dict(file=str(path), pages=len(p), hits=sum(hits))
    report.update(points=points)
    (out/'verified.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Verified', len(points), 'points', flush=True)


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
