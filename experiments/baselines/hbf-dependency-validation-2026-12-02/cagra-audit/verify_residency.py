"""Recheck archived evidence and compute capacity bounds, not device predictions."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
spec = importlib.util.spec_from_file_location('existing', HERE.parent / 'audit_existing.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
src = audit.SOURCE
rows = [json.loads(x) for x in (src / 'timeline.jsonl').read_text().splitlines()]
cfg = json.loads((src / 'config.json').read_text())
summary = json.loads((src / 'summary.json').read_text())[0]
assert hashlib.sha256((src / 'source.py').read_bytes()).hexdigest() == cfg['source_sha256']
historical = audit.check(rows, summary, cfg)
manifest = json.loads((HERE.parent / 'MANIFEST.json').read_text())
checked = []
for name, meta in manifest['files'].items():
    # Reused source and binaries must still match the earlier build's manifest.
    if name.startswith('anns-hbf-sim/') or '/build/' in name:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == meta['sha256'], name
        checked.append(name)
build_path = ROOT / 'hbf-architecture-minimal-2026-11-24/shared/cagra_build.json'
build = json.loads(build_path.read_text())
assert (build['pq_dim'], build['pq_bits'], build['graph_degree']) == (256, 8, 64)
assert build['cuvs'] == '26.02.00'
assert build['after_dropping_raw']['current_bytes'] < cfg['budget_bytes']
# Logical payload floors: excludes codebooks, coarse IDs, alignment and workspace.
capacity = []
for n in (10_004_480, 100_000_000, 1_000_000_000):
    for degree in (32, 64):
        for code_bytes in (32, 64, 256):
            graph = n * degree * 4
            codes = n * code_bytes
            capacity.append(dict(N=n, degree=degree, code_bytes=code_bytes,
                                 graph_bytes=graph, code_payload_bytes=codes,
                                 navigation_floor_bytes=graph+codes,
                                 navigation_floor_GiB=(graph+codes)/2**30))
result = dict(status='PASS', evidence='archived execution, source checks, analytical capacity floors',
              new_performance_experiment=False, hardware_calibrated=False,
              matched_manifest_files=checked, historical_identity=historical,
              build=build, capacity_floors=capacity,
              limitations=['Capacity is necessary, not sufficient for recall or speed.',
                           'No graph-compression, multi-GPU, or IVF impossibility claim.',
                           'No new GPU run or materialization benefit measured.'])
(HERE / 'verified.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(dict(status=result['status'], matched_files=len(checked), historical=historical), indent=2))
