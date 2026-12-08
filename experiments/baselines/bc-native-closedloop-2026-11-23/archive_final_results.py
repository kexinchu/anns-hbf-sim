#!/usr/bin/env python3
"""Archive completed native evidence, never indexes or mutable runtime assets."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', required=True, type=Path)
p.add_argument('--output', required=True, type=Path)
a = p.parse_args()
root = a.root.resolve()
assert not a.output.exists()
names = ['final-v1-selection.json', 'revalidation_v1.json',
         'tuning-revalidation-v1', 'confirmation-supervisor-status.json', 'data']
assert not (root / 'data/base.fbin').exists(), 'Archive queries, not the corpus'
for phase in ['test', 'counters', 'profiles']:
    folder = root / ('final-v1-' + phase)
    done = json.loads((folder / 'complete.json').read_text())
    assert done['complete'], done
    names += [folder.name, folder.name + '.json', 'confirmation-' + phase + '.log']
names += ['confirmation-freeze.log', 'revalidation-v1.log', 'run_matrix_v2.py',
          'freeze_selection.py', 'runtime_fingerprints.py', 'monitor_native.py',
          'pagesearch/page-cache-artifacts', 'pagesearch/cache-artifacts',
          'pagesearch/index-runtime.sha256']
for name in names:
    assert (root / name).exists(), name
with tarfile.open(a.output, 'x:gz', compresslevel=1) as archive:
    for name in names:
        archive.add(root / name, arcname=name, recursive=True)
digest = hashlib.sha256()
with a.output.open('rb') as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
        digest.update(chunk)
meta = dict(archive=str(a.output), size=a.output.stat().st_size,
            sha256=digest.hexdigest(), members=names,
            scope='Native result evidence, not index or executable deployment archive')
a.output.with_suffix(a.output.suffix + '.json').write_text(json.dumps(meta, indent=2) + '\n')
print(json.dumps(meta))
