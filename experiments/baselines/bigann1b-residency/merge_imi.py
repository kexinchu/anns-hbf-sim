"""Pack each IMI cell into a page-aligned extent, striping cells across two NVMe drives."""
from pathlib import Path
import json, os, time
import numpy as np

root = Path('/data/bigann1b-gate')
directories = [root/'imi-runs', Path.home()/'bigann1b-imi-runs']
while not (root/'imi.exit').exists():
    time.sleep(10)
assert (root/'imi.exit').read_text().strip() == '0'
runs = [directories[i%2]/f'run-{i:03d}' for i in range(250)]
assert all(p.with_suffix('.done').exists() for p in runs)
def mapped(p, suffix, dtype, shape):
    return np.memmap(p.with_suffix(suffix),dtype=dtype,mode='r',shape=shape)
ends = np.stack([mapped(p,'.ends','<u4',(1024**2,)) for p in runs])
assert np.all(ends[:,-1] == 4_000_000)
vectors = [mapped(p,'.vectors','u1',(4000000,128)) for p in runs]
ids = [mapped(p,'.ids','<u4',(4000000,)) for p in runs]
record = np.dtype([('id','<u4'),('v','u1',128)])
counts = np.diff(ends.sum(axis=0,dtype=np.int64),prepend=0)
assert counts.sum() == 10**9 and counts.min() >= 0
pages = (counts*record.itemsize+4095)//4096
offsets = np.zeros(len(counts),dtype=np.int64)
for disk in range(2):
    offsets[disk::2] = np.cumsum(pages[disk::2])-pages[disk::2]
files = [open(d/'cells.tmp','wb') for d in directories]
for lo in range(0,len(counts),1024):
    hi = lo+1024
    sizes = np.diff(ends[:,lo:hi],axis=1,prepend=ends[:,lo-1:lo] if lo else np.zeros((250,1),dtype='u4'))
    batch = np.empty(counts[lo:hi].sum(),dtype=record)
    starts = np.cumsum(counts[lo:hi])-counts[lo:hi]
    for i in range(250):
        first = int(ends[i,lo-1]) if lo else 0
        last = int(ends[i,hi-1])
        n = sizes[i].astype('i8')
        pos = np.repeat(starts-(np.cumsum(n)-n),n)+np.arange(last-first)
        batch['id'][pos] = ids[i][first:last]
        batch['v'][pos] = vectors[i][first:last]
        starts += n
    start = 0
    for c in range(lo,hi):
        n = counts[c]
        batch[start:start+n].tofile(files[c%2])
        files[c%2].write(bytes(int(pages[c]*4096-n*record.itemsize)))
        start += n
    if lo%65536 == 0: print(lo,flush=True)
for disk,f in enumerate(files):
    f.flush(); os.fsync(f.fileno()); f.close()
    assert (directories[disk]/'cells.tmp').stat().st_size == pages[disk::2].sum()*4096
    os.replace(directories[disk]/'cells.tmp',directories[disk]/'cells.bin')
np.savez(root/'imi-layout.tmp.npz',counts=counts,offsets=offsets)
os.replace(root/'imi-layout.tmp.npz',root/'imi-layout.npz')
