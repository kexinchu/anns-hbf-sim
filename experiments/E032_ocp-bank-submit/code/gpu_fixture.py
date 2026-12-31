"""Use a pageable corpus and a bounded device source tile for correctness-only runs."""
import os

import cupy as cp
import numpy as np

TILE_PAGES=16384  # 64 MiB of input and equally sized return target


class HostFixture:
    def __init__(self,kernels):
        # The scored destination remains GPU memory. Only the media backing changes.
        self.rows=np.empty((4*(1<<20),1024),'u1')
        self.present=np.empty(len(self.rows),bool)
        self.device=cp.empty(TILE_PAGES*4096,'u1')

    def written_count(self):
        return np.count_nonzero(self.present)

    def load(self,fd,heads,page_offsets,offsets,positions,inverse,canonical):
        canonical=canonical.get()
        self.present.fill(False)
        for head in np.unique(heads):
            lo,hi=offsets[head:head+2]
            start,end=page_offsets[head:head+2]*4096
            size=int(end-start)
            data=os.pread(fd,size,int(start))
            if len(data)!=size:
                raise OSError(f'short read for posting list {head}')
            phys=positions[lo:hi]
            ids=np.ndarray(len(phys),'<u4',data,strides=(1028,))
            np.testing.assert_array_equal(ids,inverse[phys])
            slot=canonical[phys>>2]
            if (slot<0).any():
                raise ValueError('unreferenced canonical page')
            row=4*slot+(phys&3)
            vectors=np.ndarray((len(phys),1024),'u1',data,offset=4,strides=(1028,1))
            self.rows[row]=vectors
            self.present[row]=True

    def source_tile(self,base,count):
        if not 0<count<=TILE_PAGES:
            raise ValueError('invalid source tile')
        host=self.rows[4*base:4*(base+count)].reshape(-1)
        self.device[:host.size].set(host)
        return self.device,base,count
