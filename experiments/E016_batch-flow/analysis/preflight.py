"""Guard GPU fixture capacity before reproducing the fixed benchmark.

B1..B32 are aligned subsets of B64. For the follow-up, the boundary
driver bounds each actual batch by sums of individually audited B1 counts.
"""
import hashlib,json
from pathlib import Path
import numpy as np
e=Path(__file__).resolve().parents[1]
m=json.loads((e/'results/gpu-001/run.json').read_text())
for name,h in m['dataset']['sha256'].items():
    with Path(name).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h:
            raise ValueError(f'Changed inputs: {name}. Rebuild page map and verify workspace before running.')
old=e.parent/'E012_bandwidth-prefetch/results/replay-001'
file=old/'raw/pages.npz'
digest=json.loads((old/'run.json').read_text())['raw_sha256']
with file.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==digest[str(file.relative_to(Path.cwd()))]
saved=np.load(file)
off=saved['offsets']
pages=saved['ascending']
cfg=json.loads((e/'configs/grid.json').read_text())
assert all(64%x==0 for x in cfg['batch'])
sizes={}
for b in [64,128]:
    block=b//4
    # Input page IDs are below 7.5M, so a dense histogram is sufficient.
    sizes[b]=max(np.count_nonzero(np.bincount(pages[off[k]:off[k+block]])) for k in range(0,512,block))
if sizes[64]>cfg['slot_limit']:
    raise ValueError('Page slot limit exceeded')
tr=np.load('build/tier30/spann/staged/p35.npz')
dir=np.load('build/tier30/spann/directory.npz')
fixture_pages=max(int(np.diff(dir['offsets'])[np.unique(r[m])].sum()) for r,m in zip(tr['selected_heads'].reshape(-1,8,35),tr['active'].reshape(-1,8,35)))
assert fixture_pages*4096<=512<<20
print('B64 max',sizes[64],'B128 max',sizes[128],'shard max',fixture_pages,'pages')
