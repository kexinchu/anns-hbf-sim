"""Intrinsic fanout of the frozen E031 scoring slabs, independent of scheduling."""
from pathlib import Path
import csv,numpy as np
e=Path(__file__).resolve().parents[1]
src=e.parent/'E025_shared-page/results/gpu-001/raw'
cuts=np.load(src/'trace.npz')['cuts']
pages=np.memmap(src/'old.pages.i32','<i4','r')
rows=[]
for b,(a,z) in enumerate(zip(cuts,cuts[1:])):
    for j,i in enumerate(range(a,z,524288)):
        units=pages[i:min(z,i+524288)]%20000
        freq=np.bincount(units%64,minlength=64)
        rows.append([b,j,len(units),np.count_nonzero(np.bincount(units)),np.count_nonzero(freq),freq.min(),freq.max()])
with (e/'analysis/coverage.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('batch slab pages units domains min_reads_per_domain max_reads_per_domain'.split());w.writerows(rows)
r=np.asarray(rows)
print(r.min(0),r.max(0))
