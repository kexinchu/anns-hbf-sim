"""Check the frozen files and the original sampled fingerprint of the 85 GB image."""
import hashlib
import json
from pathlib import Path

experiment = Path(__file__).resolve().parents[1]
root = experiment.parents[1]
inputs = json.loads((experiment / 'configs/inputs.json').read_text())
for name, expected in inputs['input_sha256'].items():
    with (root / name).open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'{name}: expected {expected}, got {actual}')
    print(actual, name, flush=True)
image = inputs['posting_image']
source = root / image['path']
if source.stat().st_size != image['bytes']:
    raise ValueError('posting image size changed')
h = hashlib.sha256()
with source.open('rb') as f:
    pages = image['bytes'] // 4096
    for i in range(129):
        f.seek(4096 * ((pages - 1) * i // 128))
        h.update(f.read(4096))
if h.hexdigest() != image['sample_sha256']:
    raise ValueError(f'changed posting image sample: {h.hexdigest()}')
print(h.hexdigest(), source, '129 sampled pages', flush=True)
