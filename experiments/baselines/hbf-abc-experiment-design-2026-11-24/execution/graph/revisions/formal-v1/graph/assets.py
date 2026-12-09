"""Read-only LAION backing; compact logical placement is independent of old files.

The old 4 KiB/node file is a functional backing only. Logical HBF stores packed
raw FP32, region-ordered PQ256, and region-ordered degree+R64 adjacency. No
unrequested adjacency/code payload is exposed to the search state machine.
"""
from pathlib import Path
import numpy as np


def bin_array(path, dtype, offset=0, mmap=True):
    with open(path, 'rb') as f:
        f.seek(offset)
        n, d = np.fromfile(f, '<u4', 2)
    return np.memmap(path, dtype=dtype, mode='r', offset=offset + 8,
                     shape=(int(n), int(d))) if mmap else np.fromfile(
                         path, dtype=dtype, offset=offset+8, count=int(n)*int(d)).reshape(int(n),int(d))


def align(x, a=4096):
    return (int(x) + a - 1) // a * a


class Assets:
    def __init__(self, root='/home/kec23008', router_graph=None):
        root = Path(root)
        self.base_path = root/'ANNS-Data/LAION10M/base.10M.fbin'
        self.raw = bin_array(self.base_path, '<f4')
        self.queries = bin_array(root/'ANNS-Data/LAION10M/query.10k.fbin', '<f4')
        self.n, self.d = self.raw.shape
        pq = root/'hbf-diskann-2026-11-23/laion256_pq'
        self.codes = bin_array(str(pq)+'_compressed.bin', 'u1')
        off = bin_array(str(pq)+'_pivots.bin', '<u8', mmap=False).ravel()
        self.pivots = bin_array(str(pq)+'_pivots.bin', '<f4', int(off[0]),False)
        self.centroid = bin_array(str(pq)+'_pivots.bin','<f4',int(off[1]),False).ravel()
        self.chunks = bin_array(str(pq)+'_pivots.bin','<i4',int(off[3 if len(off)==5 else 2]),False).ravel()
        assert self.codes.shape[0] == self.n and self.pivots.shape == (256,self.d)
        shared = root/'hbf-architecture-minimal-2026-11-24/a/shared/pq64'
        self.labels = np.load(shared/'labels.npy',mmap_mode='r')
        self.order = np.load(shared/'list_order.npy',mmap_mode='r')
        self.sizes = np.load(shared/'list_sizes.npy',mmap_mode='r')
        self.offsets = np.r_[0,np.cumsum(self.sizes)].astype(np.int64)
        self.centers = np.load(shared/'centers.npy')
        self.position = np.empty(self.n,np.uint32)
        self.position[self.order] = np.arange(self.n,dtype=np.uint32)
        graph_path = Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index')
        with open(graph_path,'rb') as f:
            f.seek(8); meta = np.fromfile(f,'<u8',8)
        nn, dd, self.entry, record_bytes, perpage = map(int,meta[:5])
        assert (nn,dd) == (self.n,self.d) and perpage==1
        self.degree = (record_bytes-self.d*4)//4-1
        self.graph_file = np.memmap(graph_path,dtype='u1',mode='r')
        self.adjacency = np.ndarray((self.n,self.degree+1),'<u4',buffer=self.graph_file,
                                    offset=4096+self.d*4,strides=(4096,4))
        self.code_base=align(self.raw.nbytes)
        self.adj_base=align(self.code_base+self.codes.nbytes)
        self.storage_bytes=align(self.adj_base+self.n*(self.degree+1)*4)
        assert self.storage_bytes <= 2*self.raw.nbytes
        self.router_graph = np.load(router_graph) if router_graph else None

    def region_ids(self, region):
        lo,hi=self.offsets[int(region):int(region)+2]
        return np.asarray(self.order[lo:hi],dtype=np.int64)

    def ranges(self, kind, ids):
        ids=np.asarray(ids,dtype=np.int64)
        if kind=='region':return self.ranges('codes',ids)+self.ranges('adj',ids)
        if kind=='raw': base,stride,pos=0,self.d*4,ids
        elif kind=='codes': base,stride,pos=self.code_base,self.codes.shape[1],self.position[ids]
        elif kind=='adj': base,stride,pos=self.adj_base,(self.degree+1)*4,self.position[ids]
        else: raise ValueError(kind)
        # Merge only physically contiguous requested records, without reading gaps.
        pos=np.unique(pos.astype(np.int64)); result=[]
        if len(pos):
            start=last=int(pos[0])
            for p in pos[1:]:
                p=int(p)
                if p==last+1: last=p;continue
                result.append((int(base+start*stride),int((last-start+1)*stride)))
                start=last=p
            result.append((int(base+start*stride),int((last-start+1)*stride)))
        return result

    def fetch(self, kind, ids):
        # Called only after the corresponding modeled read has completed.
        if kind=='region':return (self.fetch('codes',ids),self.fetch('adj',ids))
        return np.asarray({'raw':self.raw,'codes':self.codes,'adj':self.adjacency}[kind][ids]).copy()

    def metadata_bytes(self):
        return sum(x.nbytes for x in (self.labels,self.order,self.offsets,self.position,
                   self.centers,self.pivots,self.centroid,self.chunks)) + (0 if self.router_graph is None else self.router_graph.nbytes)


def build_router(centers, degree=32):
    """Exact squared-L2 centroid kNN graph; data-only construction, no queries."""
    x=np.asarray(centers,np.float32);n=len(x);out=np.empty((n,degree),np.int32)
    norms=np.sum(x*x,axis=1)
    for lo in range(0,n,128):
        hi=min(lo+128,n);d=norms[lo:hi,None]+norms[None,:]-2*x[lo:hi]@x.T
        d[np.arange(hi-lo),np.arange(lo,hi)]=np.inf
        # Stable ID tie break; build is outside timed query execution.
        out[lo:hi]=np.argsort(d,axis=1,kind='stable')[:,:degree]
    return out
