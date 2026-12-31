"""Independent workload audit from the earlier E025 physical pages, masks and batch counts."""
import csv
import hashlib

import numpy as np

from exercise import HERE, ROOT, sha, write_json
from independent import check


def collect():
    source = ROOT/'experiments/E025_shared-page/results/gpu-001/raw'
    wirefile = ROOT/'experiments/E032_ocp-bank-submit/results/scores-bounded-001/raw/commands.bin'
    pages = np.memmap(source/'old.pages.i32', dtype='<i4', mode='r')
    mask = np.memmap(source/'masks.u8', dtype='u1', mode='r', shape=pages.shape)
    wire = np.memmap(wirefile, dtype='<u4', mode='r').reshape(-1, 2)
    check(len(wire) == len(pages), 'unexpected wire length')
    manifests = [source/k for k in ['counts.csv', 'old.pages.i32', 'masks.u8']] + [wirefile]
    inputs = {str(k.relative_to(ROOT)): sha(k) for k in manifests}
    starts, widths = [0], [0]
    for m in range(1,16):
        lanes = [j for j in range(4) if m & (1 << j)]
        starts.append(min(lanes))
        widths.append(max(lanes)-min(lanes)+1)
    starts, widths = np.array(starts), np.array(widths)
    hist, loads = np.zeros((32,16,4),dtype='i8'), np.zeros((32,4096),dtype='i8')
    offset = useful = received = 0
    with (source/'counts.csv').open() as f:
        # E025 collected the two passes interleaved, but the arrays are batch-major.
        for r in sorted(csv.DictReader(f),key=lambda row:(int(row['b']),int(row['j']))):
            if r['mode'] != 'base':
                continue
            batch, count = int(r['b']), int(r['pages'])
            sl = slice(offset, offset + count)
            p, m = pages[sl], mask[sl]
            check(hashlib.sha256(m).hexdigest() == r['masks_sha'], 'E025 mask manifest')
            check(m.min() > 0 and m.max() < 16 and p.min() >= 0 and p.max() < 7500000, 'bad mask/page')
            f64, n64 = starts[m]*16, widths[m]*16
            check(np.array_equal(wire[sl,0], (p // 16)*64 + f64) and
                  np.array_equal(wire[sl,1], p % 16 + n64), 'GPU wire mismatch')
            hist[batch] += np.bincount((p % 16)*4 + widths[m] - 1, minlength=64).reshape(16,4)
            loads[batch] += np.bincount(p % 4096, minlength=4096)
            received += int(n64.sum()) * 64
            useful += int(np.bitwise_count(m).sum()) * 1024
            offset += count
    check(offset == len(pages), 'incomplete E025 coverage')
    groups = []
    for kind, stride in [('batch',1),('pass',16)]:
        for i in range(0,32,stride):
            bins = loads[i:i+stride].sum(axis=0)
            channels = hist[i:i+stride].sum(axis=0)
            maxima = {}
            for die, banks in [(4,4),(4,16),(16,16)]:
                cube = bins.reshape(-1,die,banks,16).sum(axis=0)
                maxima[f'bank_{die}_{banks}'] = int(cube.max())
                for cores in [1,4]:
                    buses = [
                        int(cube[d::cores].sum(axis=(0,1)).max()) for d in range(cores)]
                    maxima[f'core_{die}_{banks}_{cores}'] = max(buses)
            groups.append(dict(kind=kind,idx=i//stride,width=channels.ravel().tolist(),maxima=maxima))
    return dict(records=len(pages), span_bytes=received, lane_bytes=useful, inputs=inputs, groups=groups,
                numpy=np.__version__)


if __name__ == '__main__':
    result = collect()
    write_json(HERE/'original.json', result)
    print({k:v for k,v in result.items() if k not in ('groups','inputs')})
