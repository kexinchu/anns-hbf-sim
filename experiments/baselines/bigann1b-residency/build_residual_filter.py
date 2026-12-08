"""Build four-byte PQ residual-filters in exactly the physical order of the raw IMI records."""
from pathlib import Path
import os
import faiss
import numpy as np
import cupy as cp
root=Path('/data/bigann1b-gate')
folders=[root/'imi-runs',Path.home()/'bigann1b-imi-runs']
counts=np.load(root/'imi-layout.npz')['counts']
pages=(counts*132+4095)//4096
record=np.dtype([('id','<u4'),('v','u1',128)])
model=root/'residual-filter-subcenters.npy'
coarse = cp.asarray(np.load(root/'imi-centers.npz')['centers'])
coarse_norm = (coarse**2).sum(2)
faiss.omp_set_num_threads(6)
if not model.exists():
    base=np.memmap(root/'base.bin','u1','r',offset=8,shape=(10**9,128))
    ids=np.sort(np.random.default_rng(129).choice(len(base),131072,replace=False))
    pq=faiss.ProductQuantizer(128,8,4)
    training = base[ids].astype('f4')
    for lo in range(0,len(training),8192):
        block = cp.asarray(training[lo:lo+8192])
        for half in range(2):
            part = block[:,half*64:(half+1)*64]
            nearest = cp.argmin(coarse_norm[half]-2*part@coarse[half].T,axis=1)
            part -= coarse[half,nearest]
        training[lo:lo+len(block)] = block.get()
    pq.train(training)
    np.save(root/'residual-filter-subcenters.tmp.npy',faiss.vector_to_array(pq.centroids).reshape(8,16,16))
    os.replace(root/'residual-filter-subcenters.tmp.npy',model)
centers=cp.asarray(np.load(model))
norm=(centers**2).sum(2)
for disk,folder in enumerate(folders):
    if (folder/'residual-filter.done').exists():continue
    with (folder/'cells.bin').open('rb') as raw,(folder/'residual-filter.tmp').open('wb') as out:
        for first in range(disk,len(counts),2048):
            cells=slice(first,min(first+2048,len(counts)),2)
            sizes=counts[cells]
            lengths=pages[cells]*4096
            block=raw.read(int(lengths.sum()))
            assert len(block)==lengths.sum()
            positions=np.cumsum(lengths)-lengths
            records=np.concatenate([np.frombuffer(block,dtype=record,count=int(n),offset=int(p)) for n,p in zip(sizes,positions) if n])
            cell_ids = np.repeat(np.arange(first,min(first+2048,len(counts)),2),sizes)
            for lo in range(0,len(records),65536):
                v=cp.asarray(np.ascontiguousarray(records['v'][lo:lo+65536]),dtype='f4')
                cell = cp.asarray(cell_ids[lo:lo+len(v)])
                v[:,:64] -= coarse[0,cell//1024]
                v[:,64:] -= coarse[1,cell%1024]
                labels=[cp.argmin(norm[j]-2*v[:,16*j:16*j+16]@centers[j].T,axis=1).astype('u1') for j in range(8)]
                cp.stack([labels[j]|(labels[j+1]<<4) for j in range(0,8,2)],axis=1).get().tofile(out)
            if first//2048%64==0:print(disk,first,flush=True)
    for name in ('residual-filter',):
        tmp=folder/(name+'.tmp')
        assert tmp.stat().st_size==int(counts[disk::2].sum())*4
        os.replace(tmp,folder/(name+'.bin'))
    (folder/'residual-filter.done').touch()
