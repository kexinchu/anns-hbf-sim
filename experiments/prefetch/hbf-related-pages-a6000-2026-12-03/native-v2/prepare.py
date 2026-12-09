import numpy as np
from pathlib import Path
p=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
q=np.load(p/'test.npy');gt=np.load(p/'gt.npz')['ids']
assert q.shape[0]>=176 and q.shape[1]==200
q[:176].astype('f4').tofile('queries.f32');gt[512:512+176,:10].astype('u4').tofile('gt.u32')
print('prepared',q.shape,gt.shape)
