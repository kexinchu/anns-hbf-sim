"""Train-only bank placement for one capacity-preserving IVF layout; remote only."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import socket
assert socket.gethostname().startswith(('cloudsys', 'kexin-server'))
import argparse, hashlib, json, time
from pathlib import Path
from collections import defaultdict
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--layout', type=Path, required=True)
p.add_argument('--train', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
start = time.time()
layout = np.load(a.layout)
train = np.load(a.train)['ids']
assert layout.ndim == 1 and np.all(layout >= 0)
assert train.ndim == 2 and np.all(train >= 0) and train.max() < len(layout)
n = int(layout.max()) + 1
occupancy = np.bincount(layout, minlength=n)
assert np.all(occupancy == 5)
memberships = defaultdict(list)
for qi, row in enumerate(train):
    for pg in np.unique(layout[row]):
        memberships[int(pg)].append(qi)
touched = np.array(sorted(memberships), dtype='int64')
slots = [touched[touched % 256 == b] for b in range(256)]
limits = np.array(list(map(len, slots)))
counts = np.zeros(256, dtype='int32')
load = np.zeros((len(train), 256), dtype='int32')
physical = np.arange(n, dtype='int64')
for j, pg in enumerate(sorted(memberships, key=lambda x: (-len(memberships[x]), x))):
    qs = memberships[pg]
    local = load[qs]
    cost = (local.max(0) * 1024 + local.sum(0)).astype('int64')
    cost = cost * 1000000 + counts
    cost[counts >= limits] = 10**15
    bank = int(np.argmin(cost))
    assert counts[bank] < limits[bank]
    physical[pg] = slots[bank][counts[bank]]
    counts[bank] += 1
    load[qs, bank] += 1
    if j % 100000 == 0:
        print(json.dumps({'mapped': j, 'seconds': time.time() - start}), flush=True)
assert np.array_equal(np.sort(physical), np.arange(n))
mapped = physical[layout].astype('int32')
assert np.array_equal(np.bincount(mapped), occupancy)
np.save(a.output, mapped)
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()
report = dict(host=socket.gethostname(), train=str(a.train), train_sha256=digest(a.train),
              layout=str(a.layout), layout_sha256=digest(a.layout), output_sha256=digest(a.output),
              train_queries=len(train), touched_pages=len(touched), pages=n,
              seconds=time.time()-start, semantics='same training-only greedy bank placement as geometric/metric controls; untouched slots fixed; exact bank quotas; no validation selection')
a.output.with_suffix('.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
