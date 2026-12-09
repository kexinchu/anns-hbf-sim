"""Independent complete-only quality/width audit. Execute on kexin-server only."""
import socket
assert socket.gethostname() == 'kexin-server'
import hashlib, json
from pathlib import Path
import numpy as np

r = Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6')
source = r / 'full6_validation.json'
raw = source.read_bytes()
data = json.loads(raw)
rows = data['queries']
assert len(rows) == 2000, 'Refuse partial validation aggregation'
assert sorted(q['qid'] for q in rows) == list(range(2000))
frozen = json.loads((r/'full6_evaluator_frozen.json').read_text())
assert data['config']['script_sha256'] == frozen['sha256']
assert data['config']['six_byte_centroid_sha256'] == frozen['canonical_centroid_content_sha256']
assert hashlib.sha256((r.parent/'eval_full6.py').read_bytes()).hexdigest() == frozen['sha256']
assert data['config']['widths'] == frozen['widths']
assert data['config']['query_ids_sha256'] == hashlib.sha256(np.arange(2000,dtype='<i8').tobytes()).hexdigest()
series = {}
def append(name, strict, tied, pages):
    assert np.isfinite([strict,tied,pages]).all()
    assert 0 <= strict <= tied + 1e-12 <= 1 + 1e-12
    assert abs(strict*10-round(strict*10)) < 1e-9
    assert abs(tied*10-round(tied*10)) < 1e-9
    series.setdefault(name, []).append((strict,tied,pages))

for q in rows:
    n = q['routed_vectors']
    assert n >= 10
    for codec,widths in frozen['widths'].items():
        previous = -1.
        for width in widths:
            k = str(width)
            actual = q['actual_candidates'][f'{codec}_r{width}']
            assert actual == min(width,n)
            pages = q['pages'][codec][k]
            assert (132*actual+4095)//4096 <= pages <= 2*actual
            tied = q['tieaware'][codec][k]
            assert tied + 1e-12 >= previous
            previous = tied
            append(f'{codec}_r{width}',q['models'][codec][k],tied,pages)
    for w in frozen['cascadeW']:
        assert q['actual_candidates'][f'weak_{w}'] == min(w,n)
        previous = -1.
        for width in frozen['cascadeR']:
            x = q['cascade'][f'w{w}_r{width}']
            assert x['actual_W'] == min(w,n)
            assert x['actual_R'] == min(width,w,n)
            assert previous - 1e-12 <= x['tieaware'] <= q['weak_ceiling'][str(w)]['tieaware'] + 1e-12
            previous = x['tieaware']
            append(f'cascade_w{w}_r{width}',x['recall'],x['tieaware'],x['raw_pages'])

report = dict(queries=2000, source_sha256=hashlib.sha256(raw).hexdigest(),
              script_sha256=frozen['sha256'], invariants='complete membership, frozen evaluator and canonical book, capped widths, monotone tie-aware recall, cascade subset ceiling, direct page bounds',
              scope='Quality audit only; no configuration selected; no confirmation access; CPU evaluation runtime is not serving latency',methods={})
for name,values in series.items():
    a = np.asarray(values)
    v = {'mean_raw_pages':float(a[:,2].mean())}
    for column,label in [(0,'strict_id'),(1,'tieaware')]:
        recall = float(a[:,column].mean())
        fraction = float(np.mean(a[:,column]>=.9))
        v[label] = dict(recall10=recall,fraction_ge_0_9=fraction,
                        joint_gate=bool(recall>=.95 and fraction>=.9))
    report['methods'][name] = v
(r/'full6_validation_root_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
