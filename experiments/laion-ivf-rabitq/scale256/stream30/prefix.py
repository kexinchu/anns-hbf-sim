"""Emit ordered short-code Top-512 prefixes with each of 480 real lists visited once."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
from time import perf_counter_ns

import cupy as cp
import numpy as np
from run import check, native

OUT=Path("build/stream30/prefix")
WORK=Path("build/laion-ivf/scale/data")
FROZEN=Path("build/laion-ivf/strict256")
PROBES=480
K=512
CLOCK=perf_counter_ns
VP=ct.c_void_p
CALL=ct.CFUNCTYPE(ct.c_int,VP,VP,VP,VP)

def adapter():
    src=Path(__file__).with_name('prefix_adapter.cpp')
    dst=OUT/'adapter.so'
    OUT.mkdir(parents=True,exist_ok=True)
    if not dst.exists() or src.stat().st_mtime_ns>dst.stat().st_mtime_ns:
        tmp=OUT/f'adapter.{os.getpid()}.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),
                        '-o',str(tmp),'-ldl'],check=True)
        tmp.replace(dst)
    return dst.resolve()

class CompactIndex:
    """Resident fixture retains all 30,720 centers, original vectors and corpus IDs
    of every probed list. Missing lists have zero length. Only used for measuring
    in shared, low-free-VRAM conditions. No fixture construction is timed."""
    def __init__(self,path):
        self.path=path
        self.buf=m=np.memmap(path,'u1','r')
        n,dim,lists,extra=struct.unpack_from('<4Q',m)
        assert (n,dim,lists,extra)==(30_000_000,512,30720,0)
        self.header=bytes(m[:41])
        self.sizes=np.ndarray((lists,),'<u8',m,41)
        self.offsets=np.r_[0,self.sizes.cumsum()].astype('i8')
        off=41+8*lists+1
        self.rot=np.ndarray((512,512),'f4',m,off);off+=512*512*4
        self.cent=np.ndarray((lists,512),'f4',m,off);off+=lists*512*4
        self.norm=np.sum(self.cent**2,axis=1)
        self.arrays=[]
        for width in (64,12,8,4):
            self.arrays.append(np.ndarray((n,width),'u1',m,off))
            off+=n*width
        self.rest=m[off:]
        assert self.rest[:4].tobytes()==b'RPR1'
    def write(self,path,q,extra_lists=()):
        # Include margin against CPU/GPU rounding at the 480th centroid.
        sq=self.norm[None,:]-2*((q@self.rot)@self.cent.T)
        keep=np.zeros(len(self.sizes),bool)
        keep[np.argpartition(sq,495,axis=1)[:,:496].flatten()]=True
        if len(extra_lists):keep[extra_lists]=True
        sizes=np.where(keep,self.sizes,0)
        n=int(sizes.sum())
        header=bytearray(self.header)
        struct.pack_into('<Q',header,0,n)
        ixs=np.flatnonzero(keep)
        ix=np.concatenate([np.arange(self.offsets[i],self.offsets[i+1],dtype='i4') for i in ixs])
        assert len(ix)==n
        with path.open('wb') as f:
            f.write(header);sizes.tofile(f);f.write(b'\0')
            self.rot.tofile(f);self.cent.tofile(f)
            for arr in self.arrays:arr[ix].tofile(f)
            # For 1-bit no representatives are used. Keep optional block for
            # exact agreement on the full search pipeline's index capabilities.
            self.rest.tofile(f)
        return keep

class PrefixSearch:
    def __init__(self,libpath):
        self.a=ct.CDLL(str(adapter()),mode=ct.RTLD_GLOBAL)
        self.lib=native(libpath)
        self.a.prefix_bind.argtypes=[VP,VP]
        self.a.prefix_scan.argtypes=[VP,VP,ct.c_int,VP,VP]
        self.a.prefix_scan.restype=None
        self.callback=CALL(self.on_scan)
        self.bind(False)
        self.intermediate=[];self.ranked_lists=[]
        self.stream=cp.cuda.Stream.null
    def bind(self,on):
        assert self.a.prefix_bind(self.lib._handle,self.callback if on else None)==0
    def open(self,path):
        self.handle=VP()
        check(self.lib,self.lib.ivf_open(bytes(path),0,ct.byref(self.handle)))
    def close(self):
        self.lib.ivf_close(self.handle)
        cp.get_default_memory_pool().free_all_blocks()
    def view(self,ptr,shape,dtype):
        n=int(np.prod(shape))*np.dtype(dtype).itemsize
        mem=cp.cuda.UnownedMemory(ptr,n,self)
        return cp.ndarray(shape,dtype,cp.cuda.MemoryPointer(mem,0))
    def on_scan(self,ctx,rank_ptr,sd_ptr,si_ptr):
        try:
            b=self.b;c=self.chunk
            ranked=self.view(rank_ptr,(b,480),'i4')
            score_out=self.view(sd_ptr,(b,512),'f4')
            id_out=self.view(si_ptr,(b,512),'u4')
            for block in range(480//c):
                pairs=self.pairs
                pairs[:,:,0]=ranked[:,block*c:(block+1)*c]
                self.a.prefix_scan(ctx,pairs.data.ptr,c,self.local_scores.data.ptr,self.local_ids.data.ptr)
                # Merge each disjoint region's native Top-512 into this query's
                # running Top-512. Direct CPU read of the sorted IDs is part of
                # the time-to-address boundary.
                if block==0:
                    ranks=cp.argsort(self.local_scores,axis=1)
                    scores=cp.take_along_axis(self.local_scores,ranks,axis=1)
                    ids=cp.take_along_axis(self.local_ids,ranks,axis=1)
                else:
                    dist=cp.concatenate((scores,self.local_scores),axis=1)
                    all_ids=cp.concatenate((ids,self.local_ids),axis=1)
                    ranks=cp.argsort(dist,axis=1)[:,:512]
                    scores=cp.take_along_axis(dist,ranks,axis=1)
                    ids=cp.take_along_axis(all_ids,ranks,axis=1)
                if block+1==480//c:
                    score_out[:]=scores;id_out[:]=ids
                obs=ids.get()
                self.times.append(CLOCK())
                self.intermediate.append(obs)
            # Routing verification is diagnostic and is excluded from final
            # stage time. Input existed before all scans; copied for audit only.
            t0=CLOCK()
            self.routes=ranked.get()
            self.accounting=CLOCK()-t0
            return 0
        except BaseException as exc:
            self.error=exc
            return -1
    def search(self,q,chunk):
        b=len(q)
        self.error=None
        if (getattr(self,'b',None),getattr(self,'chunk',None))!=(b,chunk):
            self.b=b;self.chunk=chunk
            self.pairs=cp.empty((b,chunk,2),'i4')
            self.pairs[:,:,1]=cp.arange(b,dtype='i4')[:,None]
            self.local_scores=cp.empty((b,512),'f4');self.local_ids=cp.empty((b,512),'u4')
            self.gq=cp.empty((b,512),'f4');self.gids=cp.empty((b,512),'i8');self.gscore=cp.empty((b,512),'f4')
            self.stream.synchronize()
        self.intermediate=[];self.times=[];self.accounting=0
        t=CLOCK()
        self.gq.set(q)
        st=self.lib.ivf_search(self.handle,PROBES,b,K,self.gq.data.ptr,self.gids.data.ptr,self.gscore.data.ptr)
        if self.error:raise self.error
        check(self.lib,st)
        self.stream.synchronize()
        assert len(self.times)==480//chunk
        self.times[-1]=CLOCK()-self.accounting
        return np.stack(self.intermediate),np.diff([t,*self.times])*1e-6,self.gscore.get(),self.routes

def run(args):
    compact=args.compact>0
    arr=CompactIndex(WORK/'30m.short.bin') if compact else None
    libpath=Path('build/laion-ivf/ivf-precision-v1/int8-dp4a/native.so') if compact else FROZEN/'serve.so'
    ep=PrefixSearch(libpath);ep.bind(True)
    if not compact:
        # Keep the original endpoint's 6.5M hot long records and rerank staging
        # buffers resident throughout the measurement.
        from spill import Spill
        resident=Spill(30)
        ep.handle=resident.handle
    q=np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
    strict=np.load(FROZEN/'30m.p480.k512.short.npy')[256:]
    start=args.first;end=min(len(q),start+args.queries)
    assert start%max(args.batch)==0 and (end-start)%max(args.batch)==0
    step=args.compact if compact else end-start
    assert step%max(args.batch)==0
    tmp=Path(f'/dev/shm/stream30-prefix-{os.getpid()}.bin')
    blocks={(b,c):{} for b in args.batch for c in args.chunk}
    out=OUT/(args.tag or ('compact' if compact else 'resident'))
    out.mkdir(parents=True,exist_ok=True)
    peak=0
    try:
        for i in range(start,end,step):
            if compact:
                keep=arr.write(tmp,q[i:min(i+step,end)])
                ep.open(tmp);tmp.unlink()
            else:assert ep.handle
            try:
                for b,c in blocks:
                    # Prime kernels after opening this serving index.
                    ep.search(q[i:i+b],c)
                for b in args.batch:
                    for row in range(i,min(end,i+step),b):
                        for c in args.chunk[::(-1 if row//b%2 else 1)]:
                            ids,ms,scores,routes=ep.search(q[row:row+b],c)
                            if compact:assert keep[routes].all()
                            assert (np.diff(scores,axis=1)>=0).all()
                            assert all(len(np.unique(x))==480 for x in routes)
                            blocks[b,c][row]=ids,ms,scores,routes
            finally:
                used=cp.cuda.runtime.memGetInfo();peak=max(peak,used[1]-used[0])
                if compact:ep.close()
                else:resident.memory()
            print('processed',i,min(i+step,end),'gpu-used-GiB',round(peak/2**30,3),flush=True)
    finally:
        if tmp.exists():tmp.unlink()
    for (b,c),rows in blocks.items():
        ids,ms,scores,routes=[np.stack(v) for v in zip(*[rows[i] for i in sorted(rows)])]
        observed=ids[:,-1].reshape(-1,512)
        overlap=np.array([len(np.intersect1d(a,t)) for a,t in zip(observed,strict[start:end])])
        # A full-list single-wave control with the same native methods makes
        # distinguishing tolerance/tie differences from changed probe sets possible.
        path=out/f'b{b}.c{c}.npz'
        with path.with_suffix('.part').open('wb') as dest:
            np.savez(dest,prefix_ids=ids.astype('i4'),gpu_ms=ms,final_scores=scores,
                     routes=routes,final_short_overlap=overlap,first=start,compact=compact,peak_gib=peak/2**30)
        path.with_suffix('.part').replace(path)
        print(path,'mean ms',np.round(ms.mean(0),3),'min/avg overlap',overlap.min(),overlap.mean(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--batch',nargs='+',type=int,default=[4]);p.add_argument('--chunk',nargs='+',type=int,default=[480,240,120,60])
    p.add_argument('--compact',type=int,default=0);p.add_argument('--first',type=int,default=0);p.add_argument('--queries',type=int,default=1024)
    p.add_argument('--tag');run(p.parse_args())
