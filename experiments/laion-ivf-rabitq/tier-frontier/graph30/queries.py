from pathlib import Path
import struct
import numpy as np

out=Path('build/tier30/graph')
out.mkdir(parents=True,exist_ok=True)
data=Path('build/laion-ivf')
for name,q in [('test',np.load(data/'graph-v1/query.npy',mmap_mode='r')[:1024]),
               ('cal',np.load(data/'data/query.npy',mmap_mode='r')[128:384])]:
    assert q.shape[1]==512 and q.dtype==np.float32
    with (out/f'{name}.queries').open('wb') as f:
        f.write(struct.pack('<II',*q.shape))
        q.tofile(f)
t=np.load(data/'scale/data/30m.gt.npy',mmap_mode='r')
assert t.shape==(1280,10)
