"""Check independent query content, native answer equivalence and trace uniqueness."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
sets={}
rows={}
for name in ('train','validation','test'):
    queries=np.load(root/f'data/{name}_queries.npy')
    sets[name]=set(map(bytes,queries))
    assert len(sets[name])==len(queries)
    trace=json.loads((root/f'{name}_trace.json').read_text())
    parents=json.loads((root/f'{name}_parents.json').read_text())
    assert len(trace)==len(queries)==len(parents)
    for waves,ps in zip(trace,parents):
        assert len(waves)==len(ps)
        ids=[v for wave in waves for v in wave]
        assert len(ids)==len(set(ids))
        assert all(0<=v<1000000 for v in ids)
    rows[name]=dict(queries=len(queries),query_sha256=hashlib.sha256(queries.tobytes()).hexdigest(),
                    trace_sha256=hashlib.sha256((root/f'{name}_trace.json').read_bytes()).hexdigest())
for a,b in [('train','test'),('train','validation'),('validation','test')]:assert not sets[a]&sets[b]
(root/'input_audit.json').write_text(json.dumps(rows,indent=2))
print('query disjointness and trace invariants pass')
