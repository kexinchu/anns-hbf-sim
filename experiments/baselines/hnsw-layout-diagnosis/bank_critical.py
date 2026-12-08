"""Fit shared page banks to exposed cold-page work while preserving exact bank capacity."""
from pathlib import Path
import json
import numpy as np
import subprocess
R=Path(__file__).resolve().parent
D=R.parent/'hnsw-layout-generalization'
layout=np.load(D/'layouts/gorder.npy')//8
traces=json.loads((D/'train4096_io_trace.json').read_text())
waves=[]
for query in traces:
    seen=set()
    for wave in query:
        pages=set(map(int,layout[wave])) if wave else set()
        waves.append(sorted(pages-seen))
        seen.update(pages)
with (R/'bank_train.bin').open('wb') as f:
    np.asarray([len(waves),int(layout.max())+1],dtype='<u4').tofile(f)
    for w in waves:
        np.asarray([len(w),*w],dtype='<u4').tofile(f)
banks=np.load(D/'layouts/gorder4096_strict_banks.npy').astype('<u2')
banks.tofile(R/'bank_initial.bin')
subprocess.run([str(R/'bank_critical'),str(R/'bank_train.bin'),str(R/'bank_initial.bin'),str(R/'bank_swap_'),'2000000'],check=True)
for path in R.glob('bank_swap_*.bin'):
    b=np.fromfile(path,dtype='<u2')
    assert np.array_equal(np.bincount(b),np.bincount(banks))
    np.save(path.with_suffix('.npy'),b)
