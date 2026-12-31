"""CPU reconstruction for the disjoint calibration short-list's kth scores."""
import json
from pathlib import Path
import numpy as np
from stream30.prefix import CompactIndex
from kernel_build import OUT

idx=CompactIndex(Path('build/laion-ivf/scale/data/30m.short.bin'))
pids=idx.arrays[3].view('u4').ravel()
inverse=np.empty(len(pids),'i4')
inverse[pids]=np.arange(len(pids),dtype='i4')
qfile='build/laion-ivf/data/query.npy'
q=np.load(qfile)[128:384]@idx.rot
ids=np.load('build/laion-ivf/strict256/30m.p480.k512.short.npy')[:256]
bits=idx.arrays[0].reshape(-1,16,4)
factor=idx.arrays[1].view('f4')
kth=[]
for v, selected in zip(q,ids):
    pos=inverse[selected]
    cl=np.searchsorted(idx.offsets[1:],pos,side='right')
    ones=np.unpackbits(bits[pos][:,:,::-1].copy(),axis=-1).reshape(-1,512)
    score=factor[pos,0]+np.sum((v-idx.cent[cl])**2,axis=1)+factor[pos,1]*(ones@v-0.5*v.sum())
    kth.append(float(score.max()))
result={'gate':float(np.median(kth)),'quantiles':np.quantile(kth,[0,.1,.25,.5,.75,.9,1]).tolist(),
        'source':qfile,'start':128,'stop':384,'kth':512,'nprobe':480,'arithmetic':'CPU reconstruction on saved native Top-512'}
(OUT/'calibration_cpu.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
