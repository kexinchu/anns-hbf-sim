"""Remote-only actual candidate batch replay, cold full-page service model."""
import socket
assert socket.gethostname().startswith(('cloudsys', 'kexin-server'))
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from legacy_simulate import simulate

p = argparse.ArgumentParser()
p.add_argument('--candidates', type=Path, required=True)
p.add_argument('--key', default='ids')
p.add_argument('--layout', type=Path, required=True)
p.add_argument('--batch', type=int, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
z = np.load(a.candidates)
ids = z[a.key]
layout = np.load(a.layout, mmap_mode='r')
assert ids.ndim == 2 and (ids >= 0).all() and ids.max() < len(layout)
assert len(ids) % a.batch == 0
rows = []
for lo in range(0, len(ids), a.batch):
    queries = [{int(page):4096 for page in layout[row]} for row in ids[lo:lo+a.batch]]
    union = set().union(*(q.keys() for q in queries))
    result = simulate(queries, banks=256, channels=16, tr=2.72,
                      cbw=24000., slots=2, full=True, outstanding=32)
    assert result['senses'] == len(union)
    assert result['bytes'] == 4096 * len(union)
    rows.append(dict(start=lo, uncoalesced_pages=sum(map(len, queries)), **result))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

a.output.write_text(json.dumps(dict(
    host=socket.gethostname(), batch=a.batch, candidates=str(a.candidates),
    candidate_sha256=digest(a.candidates), layout=str(a.layout),
    layout_sha256=digest(a.layout), key=a.key, shape=list(ids.shape),
    semantics='all batch candidates ready together; cold full pages; cross-query coalescing; no raw scoring or GPU overlap',
    rows=rows, means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='start'}), indent=2))
print(a.output, flush=True)
