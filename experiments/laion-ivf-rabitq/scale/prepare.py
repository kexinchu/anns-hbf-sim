"""Build 10 independent IVF partitions with a shared rotation and concatenate their lists."""
import ctypes
import os
import struct
import sys
from pathlib import Path

import cupy as cp
import numpy as np

from graph_hbf_ab import ivf_file_arrays
from ivf_bitwidth import assignments_from_cells
from run import native, check

ROOT = Path('build/laion-ivf')
S = ROOT / 'scale'
WORK = S / 'data'
SHARDS = [0, 2, 3, 4, 5, 6, 7, 9, 10, 11]
N = 1_000_000
D = 512
REF = ROOT / 'data/ivf1024-rabitq7.bin'

def path(i):
    return REF if i == 0 else WORK / f'{i:03}.index'

def encode(i):
    raw = np.load(WORK / f'{i:03}.npy', mmap_mode='r')
    assert len(raw) >= N and raw.shape[1] == D and raw.dtype == np.float16
    x = cp.asarray(np.asarray(raw[:N], dtype='f4'))
    tmp = path(i).with_suffix('.tmp')
    lib = native(ROOT / 'native.so')
    check(lib, lib.ivf_build(x.data.ptr, N, 7, bytes(tmp)))
    sizes, ids, rot, cent, *_ = ivf_file_arrays(tmp)
    refrot = ivf_file_arrays(REF)[2]
    if not np.array_equal(rot, refrot):
        labels = cp.asarray(assignments_from_cells(sizes, ids))
        centers = cp.asarray((cent.astype('f8') @ rot.T.astype('f8')).astype('f4'))
        rec = ctypes.CDLL(str(ROOT/'ivf-bits-v1/recode_ivf.so'))
        rec.ivf_recode.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int,ctypes.c_char_p,ctypes.c_char_p]
        rec.ivf_recode_error.restype = ctypes.c_char_p
        if rec.ivf_recode(x.data.ptr, centers.data.ptr, labels.data.ptr, 7, bytes(REF), bytes(path(i))):
            raise RuntimeError(rec.ivf_recode_error())
        tmp.unlink()
    else:
        tmp.replace(path(i))

def merge():
    shards = [ivf_file_arrays(path(i)) for i in SHARDS]
    header = bytearray(REF.open('rb').read(41))
    struct.pack_into('<Q',header,0,N*len(SHARDS))
    struct.pack_into('<Q',header,16,1024*len(SHARDS))
    outpath = WORK/'10m.bin'
    with outpath.with_suffix('.tmp').open('wb') as f:
        f.write(header)
        for s in shards: s[0].tofile(f)
        f.write(b'\x00')
        shards[0][2].tofile(f)
        for s in shards:
            assert np.array_equal(s[2],shards[0][2])
            s[3].tofile(f)
        for kind in ('sign','short factors','long','extra factors','ids'):
            for j,(i,s) in enumerate(zip(SHARDS,shards)):
                if kind=='sign': s[4].tofile(f)
                if kind=='short factors':
                    start=s[4].ctypes.data-s[4].base.ctypes.data+s[4].nbytes
                    np.memmap(path(i),dtype='u1',mode='r',offset=start,shape=(12*N,)).tofile(f)
                if kind=='long': s[5].tofile(f)
                if kind=='extra factors': s[6].tofile(f)
                if kind=='ids': (s[1]+np.uint32(j*N)).tofile(f)
        f.write(struct.pack('<IQ',0x31525052,len(shards)*1024*D*4))
        for i in SHARDS:
            with path(i).open('rb') as src:
                src.seek(-1024*D*4,2)
                f.write(src.read())
    outpath.with_suffix('.tmp').replace(outpath)

def prepare_exact(count):
    # Disk offsets correspond to original corpus IDs. All 4 KiB pages are aligned.
    dest=WORK/f'{count}m.f16'
    with dest.with_suffix('.rawtmp').open('wb') as f:
        for i in SHARDS[:count]:
            np.load(WORK/f'{i:03}.npy',mmap_mode='r')[:N].tofile(f)
    dest.with_suffix('.rawtmp').replace(dest)
    q=np.concatenate([np.load(ROOT/'data/query.npy')[128:384],np.load(ROOT/'graph-v1/query.npy')[:1024]])
    if count==1:
        gt=np.concatenate([np.load(ROOT/'data/truth.npy')[128:384],np.load(ROOT/'graph-v1/truth.npy')[:1024]])
    else:
        x=np.memmap(dest,dtype='f2',mode='r',shape=(count*N,D))
        gq=cp.asarray(q)
        # Exhaustive FP32 dot products, followed by FP64 ordering of the shortlist.
        vals=cp.full((len(q),32),cp.inf,cp.float32)
        ids=cp.zeros(vals.shape,cp.int32)
        for off in range(0,len(x),8192):
            gx=cp.asarray(x[off:off+8192],dtype=cp.float32)
            dist=cp.sum(gx*gx,axis=1)[None,:]-2*(gq@gx.T)
            sel=cp.argpartition(dist,31,axis=1)[:,:32]
            v=cp.concatenate([vals,cp.take_along_axis(dist,sel,axis=1)],axis=1)
            i=cp.concatenate([ids,sel.astype(cp.int32)+off],axis=1)
            sel=cp.argpartition(v,31,axis=1)[:,:32]
            vals=cp.take_along_axis(v,sel,axis=1); ids=cp.take_along_axis(i,sel,axis=1)
        ids=ids.get()
        d=np.sum((x[ids].astype('f8')-q[:,None,:])**2,axis=2)
        gt=np.take_along_axis(ids,np.lexsort((ids,d))[:,:10],axis=1)
        # Cross-check disjoint calibration and test rows with explicit FP64 differences.
        for qi in (191, 487, 1133):
            top_dist=np.full(10,np.inf)
            top_ids=np.zeros(10,dtype='i8')
            for off in range(0,len(x),8192):
                delta=x[off:off+8192].astype('f8')-q[qi]
                dist=np.einsum('ij,ij->i',delta,delta)
                sel=np.argpartition(dist,9)[:10]
                scores=np.r_[top_dist,dist[sel]]
                labels=np.r_[top_ids,off+sel]
                take=np.lexsort((labels,scores))[:10]
                top_dist,top_ids=scores[take],labels[take]
            assert np.array_equal(np.sort(gt[qi]),np.sort(top_ids)), (qi,gt[qi],top_ids)
    np.save(WORK/f'{count}m.gt.npy',gt)

if __name__=='__main__':
    if sys.argv[1]=='encode': encode(int(sys.argv[2]))
    elif sys.argv[1]=='merge': merge()
    else: prepare_exact(int(sys.argv[2]))
