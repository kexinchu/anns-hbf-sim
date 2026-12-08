"""Independent complete-only audit; numerical execution restricted to kexin-server."""
import socket
assert socket.gethostname() == 'kexin-server'
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path('/home/kexin/ivf-shared-layout-2026-11-18')
R = ROOT / 'resident8'
EXPECTED_SOURCE = 'a5d0b1fef75fe4e4451c6927e52bd297394901c3ce9dff867d630e8026060df0'
WIDTHS = [2000, 5000, 10000, 20000]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

data = json.loads((R / 'full8_validation.json').read_text())
rows, config = data['queries'], data['config']
assert len(rows) == 2000, 'Refuse partial validation aggregation'
assert sorted(row['qid'] for row in rows) == list(range(2000))
assert config['source_sha256'] == EXPECTED_SOURCE == sha(ROOT / 'eval_full8.py')
assert config['widths'] == WIDTHS and config['nprobe'] == 317
assert config['confirmation_access'] is False
assert config['quality_gate'] == {'mean_recall': .95, 'fraction_recall_ge90': .90}
assert config['query_ids_sha256'] == hashlib.sha256(np.arange(2000, dtype='<i8').tobytes()).hexdigest()
assert config['complete_sha256'] == sha(R / 'full_pq8x8_complete.json')
assert config['audit_sha256'] == sha(R / 'full8_complete_audit.json')
assert config['frozen_routes_sha256'] == sha(ROOT / 'resident6/validation2000_routes.npz')
build = json.loads((R / 'full_pq8x8_complete.json').read_text())
audit = json.loads((R / 'full8_complete_audit.json').read_text())
assert build['complete'] and build['vectors_done'] == build['expected_vectors'] == 1_000_000_000
assert audit['exact_parity'] and audit['immutable_sources_pass'] and audit['sampled_cells'] == 256
assert config['canonical_centroid_sha256'] == build['canonical_centroid_sha256'] == audit['canonical_centroid_sha256']
assert config['code_file_sha256'] == audit['file_sha256']

for row in rows:
    n = row['routed_vectors']
    assert isinstance(n, int) and n >= 10
    previous_tied, previous_pages = -1., -1
    for width in WIDTHS:
        k = str(width)
        actual = row['actual_candidates'][k]
        strict, tied, pages = row['models'][k], row['tieaware'][k], row['pages'][k]
        assert actual == min(n, width)
        assert np.isfinite([strict, tied, pages]).all()
        assert 0 <= strict <= tied + 1e-12 <= 1 + 1e-12
        assert abs(strict * 10 - round(strict * 10)) < 1e-9
        assert abs(tied * 10 - round(tied * 10)) < 1e-9
        assert tied + 1e-12 >= previous_tied
        assert isinstance(pages, int) and (132 * actual + 4095) // 4096 <= pages <= 2 * actual
        assert pages >= previous_pages
        previous_tied, previous_pages = tied, pages

def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return [center-half, center+half]

published = json.loads((R / 'full8_validation_summary.json').read_text())
assert published['queries'] == 2000 and published['config'] == config
result = {'queries': 2000, 'source_sha256': sha(R / 'full8_validation.json'),
          'evaluator_sha256': EXPECTED_SOURCE, 'methods': {},
          'scope': 'Independent complete-only CPU quality audit; not native GPU qualification or serving latency; no configuration selected.'}
for width in WIDTHS:
    k = str(width)
    strict = np.array([row['models'][k] for row in rows])
    tied = np.array([row['tieaware'][k] for row in rows])
    success = int((strict >= .9).sum())
    values = dict(strict_mean=float(strict.mean()), strict_fraction_ge90=success/2000,
                  distance_mean=float(tied.mean()), distance_fraction_ge90=float((tied >= .9).mean()),
                  passes_both=bool(strict.mean() >= .95 and success/2000 >= .9),
                  mean_raw_pages=float(np.mean([row['pages'][k] for row in rows])))
    for name, value in values.items():
        assert published['results'][k][name] == value, (k, name)
    values['strict_fraction_wilson95'] = wilson(success, 2000)
    values['capped_queries'] = sum(row['actual_candidates'][k] < width for row in rows)
    result['methods'][k] = values
target = R / 'full8_validation_root_audit.json'
temporary = target.with_suffix('.tmp')
temporary.write_text(json.dumps(result, indent=2))
temporary.replace(target)
print(json.dumps(result, indent=2))
