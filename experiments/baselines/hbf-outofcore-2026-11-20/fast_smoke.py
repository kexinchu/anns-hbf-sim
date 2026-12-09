import socket,json
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
from fast_engine import FastEngine
from page_engine import P
cp.get_default_memory_pool().set_limit(size=26*1024**3)
d=np.load(P/'producer/data/imi-layout.npz');e=FastEngine(cp.asarray(np.load(P/'frozen_positions.npy')),np.load(P/'frozen_cells.npy'),d['counts'],d['offsets']);e.audit_all_scores=True;e.answer_tag='fast_smoke_'
r=e.batch(0,64,'query');assert int(cp.count_nonzero(e.pinned).get())==0
(P/'fast_smoke.json').write_text(json.dumps(dict(complete=True,row=r),indent=2));print('FAST CACHE ALL-SCORE AUDIT PASSED',flush=True)
