"""Run the frozen causal ledger audit with explicit input paths, no GPU search."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--inputs', type=Path, required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[2]
source = root / 'experiments/prefetch/hbf-related-pages-a6000-2026-12-03/tree-bound-replay-20261207-usk6lwx_/audit_replay.py'
# Only the historical absolute data location changes; all assertions stay intact.
text = source.read_text()
old = "src=Path('/dev/shm/hbf-fused-top8-v23-20261207')"
if text.count(old) != 1:
    raise ValueError('unexpected frozen auditor source; review adapter')
replay = a.inputs.resolve() / 'replay'
reference = a.inputs.resolve() / 'reference'
for name in ['full-b1-r0.jsonl', 'full-b8-r0.jsonl']:
    if not (reference / name).is_file():
        raise FileNotFoundError(reference / name)
adapter = replay / 'audit_portable.py'
with adapter.open('x') as f:
    f.write(text.replace(old, 'src=Path(' + repr(str(reference)) + ')'))
(replay / 'PORTABLE_ADAPTER.json').write_text(json.dumps({
    'original_source': str(source.relative_to(root)),
    'original_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest(),
    'change': 'reference input path only; unchanged lifecycle, causal and answer assertions',
    'scope': 'historical full B1/B8 ledger audit; not rerunning online search'
}, indent=2) + '\n')
subprocess.run([sys.executable, str(adapter), 'full-b1', 'full-b8'], check=True)
