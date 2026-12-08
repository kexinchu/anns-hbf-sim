"""Build four-byte PQ filters in exactly the physical order of the raw IMI records."""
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
model=root/'filter-subcenters.npy'
faiss.omp_set_num_threads(6)
if not model.exists():
    base=np.memmap(root/'base.bin','u1','r',offset=8,shape=(10**9,128))
    ids=np.sort(np.random.default_rng(129).choice(len(base),131072,replace=False))
    pq=faiss.ProductQuantizer(128,8,4)
    pq.train(base[ids].astype('f4'))
    np.save(root/'filter-subcenters.tmp.npy',faiss.vector_to_array(pq.centroids).reshape(8,16,16))
    os.replace(root/'filter-subcenters.tmp.npy',model)
centers=cp.asarray(np.load(model))
norm=(centers**2).sum(2)
for disk,folder in enumerate(folders):
    if (folder/'filter.done').exists():continue
    with (folder/'cells.bin').open('rb') as raw,(folder/'filter.tmp').open('wb') as out,(folder/'ids.tmp').open('wb') as idout:
        for first in range(disk,len(counts),2048):
            cells=slice(first,min(first+2048,len(counts)),2)
            sizes=counts[cells]
            lengths=pages[cells]*4096
            block=raw.read(int(lengths.sum()))
            assert len(block)==lengths.sum()
            positions=np.cumsum(lengths)-lengths
            records=np.concatenate([np.frombuffer(block,dtype=record,count=int(n),offset=int(p)) for n,p in zip(sizes,positions) if n])
            records['id'].tofile(idout)
            for lo in range(0,len(records),65536):
                v=cp.asarray(np.ascontiguousarray(records['v'][lo:lo+65536]),dtype='f4')
                labels=[cp.argmin(norm[j]-2*v[:,16*j:16*j+16]@centers[j].T,axis=1).astype('u1') for j in range(8)]
                cp.stack([labels[j]|(labels[j+1]<<4) for j in range(0,8,2)],axis=1).get().tofile(out)
            if first//2048%64==0:print(disk,first,flush=True)
    for name in ('ids','filter'):
        tmp=folder/(name+'.tmp')
        assert tmp.stat().st_size==int(counts[disk::2].sum())*4
        os.replace(tmp,folder/(name+'.bin'))
    (folder/'filter.done').touch()
