"""Use published SET refinement with IVF candidate sets instead of graph traversals.

No graph edges exist in this IVF adapter. The source algorithm is unchanged;
its graph-neighbour candidate proposal is empty. This is an adaptation, not a
reproduction of the paper's graph index or hybrid-cache engine.
"""
import socket
assert socket.gethostname().startswith(('cloudsys', 'kexin-server'))
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--source', type=Path, required=True)
p.add_argument('--train', type=Path, required=True)
p.add_argument('--start', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--width', type=int, required=True)
p.add_argument('--capacity', type=int, default=10)
p.add_argument('--freeze-uncovered', action='store_true')
a=p.parse_args()
sys.path.insert(0,str(a.source.resolve()))
from hyperpage.layout import refine_layout

ids=np.load(a.train)['ids'][:,:a.width]
assert ids.ndim==2 and (ids>=0).all()
assert all(len(np.unique(row))==len(row) for row in ids)
start=np.load(a.start)
assert ids.max()<len(start)
ptr=np.arange(len(ids)+1,dtype=np.int64)*a.width
nodes=ids.astype(np.int32).ravel()
graph=(np.zeros(len(start)+1,dtype=np.int64),np.empty(0,dtype=np.int32))
page,info=refine_layout('SET',(ptr,nodes),graph,start,a.capacity,20261118,
                       max_passes=8,freeze_uncovered=a.freeze_uncovered)
assert len(page)==len(start)
assert np.array_equal(np.bincount(page),np.bincount(start))
a.output.parent.mkdir(parents=True,exist_ok=True)
np.save(a.output,page)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
info.update(host=socket.gethostname(),train=str(a.train),train_sha256=sha(a.train),
            start=str(a.start),start_sha256=sha(a.start),output_sha256=sha(a.output),
            adaptation='IVF per-query candidate sets; empty graph; no persistent host cache',
            source_commit='6a9a5d538c1854e3670e7871fd1eec07fc9d4da8')
a.output.with_suffix('.json').write_text(json.dumps(info,indent=2))
print(json.dumps(info),flush=True)
