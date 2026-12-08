import socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
from page_engine import Engine,P
cp.get_default_memory_pool().set_limit(size=26*1024**3)
reserved=cp.empty(8000000000,'u1')
layout=np.load(P/'producer/data/imi-layout.npz');cells=np.load(P/'frozen_cells.npy');pos=cp.asarray(np.load(P/'frozen_positions.npy'))
e=Engine(pos,cells,layout['counts'],layout['offsets']);e.batch(0,64,'page');e.reset();e.answer_tag='large_preflight_'
r=e.batch(0,4096,'page')
(P/'page_large_preflight.json').write_text(json.dumps(dict(complete=True,row=r,index_footprint_reservation_bytes=reserved.nbytes,scope='Large-shape page replay validation. Index bytes reserved, candidate generator not run; not integrated endpoint.'),indent=2));print('LARGE PAGE PREFLIGHT PASSED',flush=True)
