import socket,json,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
from page_engine import Engine,P
cp.get_default_memory_pool().set_limit(size=26*1024**3)
layout=np.load(P/'producer/data/imi-layout.npz');cells=np.load(P/'frozen_cells.npy');pos=cp.asarray(np.load(P/'frozen_positions.npy'))
e=Engine(pos,cells,layout['counts'],layout['offsets']);rows=[]
e.audit_all_scores=True
for mode in ['query','page']:
 e.reset();rows.append(e.batch(0,64,mode))
(P/'page_smoke.json').write_text(json.dumps(dict(complete=True,rows=rows),indent=2));print('PAGE SMOKE PASSED',flush=True)
