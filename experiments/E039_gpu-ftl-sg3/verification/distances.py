"""Check every returned squared L2 distance from the original canonical rows on CPU."""
import argparse
from pathlib import Path
import os
import hashlib
import json

import numpy as np
from ledger import ROOT, H, E38, digest


def main(runs):
    cfg = json.loads((E38.parent / 'input/contract.json').read_text())
    query_path = ROOT / 'build/laion-ivf/graph-v1/query.npy'
    truth_path = ROOT / cfg['truth']
    assert digest(truth_path) == cfg['truth_sha256']
    query = np.load(query_path)[:1024]
    truth = np.load(truth_path)[256:1280]
    assert query.shape == (1024, 512) and query.dtype == '<f4' and truth.shape == (1024, 10)
    for k, run in enumerate(runs):
        p = run / 'raw/keys.npy'
        report = json.loads((H / (run.name + '.json')).read_text())
        assert digest(run / 'run.json') == report['manifest_sha256']
        media = json.loads((run / 'raw/media.json').read_text())
        assert media['inputs'][str(query_path)] == digest(query_path)
        result = np.load(p).reshape(1024, 10)
        assert hashlib.sha256(result.tobytes()).hexdigest() == report['payload']['ordered_sha256']
        if k == 0:
            canonical = Path(media['image']['canonical_source'])
            keys = result
        else:
            assert np.array_equal(keys, result)
            assert canonical == Path(media['image']['canonical_source'])
    assert canonical.stat().st_size == 30_000_000 * 1024
    ids = keys.astype('<u4')
    assert ids.max() < 30_000_000
    fd = os.open(canonical, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        raw = b''.join(os.pread(fd, 1024, 1024 * int(i)) for i in ids.reshape(-1))
    finally:
        os.close(fd)
    x = np.frombuffer(raw, '<f2').reshape(1024, 10, 512)
    d = x.astype('<f4') - query[:, None, :]
    # Emulate 32 lanes. Multiply FP32 differences in double precision and
    # round back to FP32 after adding each element. Check the resulting
    # bits on this input. This is not a general CUDA FMA implementation.
    lane = np.zeros((1024, 10, 32), '<f4')
    for col in range(0, 512, 32):
        u = d[:, :, col:col+32].astype('<f8')
        lane[:] = u*u + lane
    for half in (16, 8, 4, 2, 1):
        lane[:, :, :half] += lane[:, :, half:2*half]
    predicted = lane[:, :, 0]
    assert np.array_equal(predicted.view('<u4'), (keys >> 32).astype('<u4'))
    double = np.sum((x.astype('<f8') - query[:, None, :])**2, axis=2)
    assert np.all(np.diff(double, axis=1) >= 0)
    exact = double == 0
    assert np.all((ids[:, 0] == truth[:, 0]) | ~exact[:, 0])
    hits = (ids[:, :, None] == truth[:, None, :]).any(axis=2).sum(axis=1)
    assert int(hits.sum()) == 9742
    def describe(selection):
        return dict(queries=len(hits[selection]), hits=int(hits[selection].sum()),
                    recall=float(hits[selection].mean() / 10))
    _, unique = np.unique(query, axis=0, return_index=True)
    print(json.dumps(dict(runs=[p.name for p in runs], queries=len(query),
          distinct_query_vectors=len(unique),
          query_sha256=digest(query_path), canonical_rows_sha256=hashlib.sha256(raw).hexdigest(),
          confirmed_distances_per_run=predicted.size,
          max_abs_error_fp64=float(np.max(np.abs(double-predicted))),
          zero_distance_keys=int(exact.sum()), queries_with_zero_distance=int(exact.any(axis=1).sum()),
          distinct_returned_ids=len(np.unique(ids)),
          descriptive_subsets=dict(zero=describe(exact[:, 0]), nonzero=describe(~exact[:, 0]),
                                   distinct=describe(unique))), indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    main([p.resolve() for p in parser.parse_args().runs])
