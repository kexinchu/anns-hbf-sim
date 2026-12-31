"""Measure complete serial microbatch service, then replay independent open arrivals.

Only in the HBF arms is the raw payload staged off-clock: the simulator replaces
that fixture copy. Index search, page planning, feedback and exact GPU work are timed.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np

from prepare import ROOT, S, WORK, N, D, REF
from graph_hbf_ab import media_model
from run import native, check, recall

TARGET = .95
LAT_MS = 10.
MODES = ['vram','dram','nvme','hbf-fixed','hbf-feedback','hbf-256','feedback-256']
clock=perf_counter_ns

class Bench:
    def __init__(self, count, *, library=None, index=None, disk_path=None):
        self.count=count
        self.raw=np.memmap(WORK/f'{count}m.f16',mode='r',dtype='f2',shape=(count*N//4,4,D))
        self.q=np.concatenate([np.load(ROOT/'data/query.npy')[128:384],np.load(ROOT/'graph-v1/query.npy')[:1024]])
        self.truth=np.load(WORK/f'{count}m.gt.npy')
        self.lib=native(library or (ROOT/'ivf-precision-v1/int8-dp4a/native.so' if count==1 else S/'serve.so'))
        self.handle=ct.c_void_p()
        check(self.lib,self.lib.ivf_open(bytes(index or (REF if count==1 else WORK/'10m.bin')),0,ct.byref(self.handle)))
        self.stream=cp.cuda.Stream.null
        self.hbf=media_model(ROOT/'graph-v1/hbf_read.so')
        self.disk=ct.CDLL(str(S/'disk.so'))
        self.disk.disk_open.argtypes=[ct.c_char_p]
        self.disk.disk_read.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
        err=self.disk.disk_open(bytes(disk_path or (WORK/f'{count}m.f16')))
        if err: raise OSError(err,os.strerror(err))
        self.gq=cp.empty((128,D),'f4')
        self.buf=cp.cuda.alloc_pinned_memory(128*256*4096+4096)
        skip=(-self.buf.ptr)%4096
        self.host=np.ndarray((128*256,4,D),dtype='f2',buffer=self.buf,offset=skip)
        self.stage=cp.empty(self.host.shape,dtype='f2')
        self.l2=cp.RawKernel(r"""
        #include <cuda_fp16.h>
        extern "C" __global__ void exact(const half* pages,const int* slots,const float* q,
                                         float* dist,int r) {
          int row=blockIdx.y, rank=blockIdx.x;
          int slot=slots[row*r+rank];
          if(slot<0) return;
          float part=0;
          for(int j=threadIdx.x;j<512;j+=32) {
             float d=__half2float(pages[slot*512LL+j])-q[row*512+j];
             part=fmaf(d,d,part);
          }
          for(int n=16;n;n/=2)part+=__shfl_down_sync(0xffffffff,part,n);
          if(threadIdx.x==0)dist[row*r+rank]=part;
        }""",'exact')
        self.params=None
        self.device_corpus=None
        self.peak=0

    def memory(self):
        free,total=cp.cuda.runtime.memGetInfo()
        self.peak=max(self.peak,total-free)
        if self.peak>7*2**30: raise RuntimeError(f'VRAM cap exceeded: {self.peak}')

    def search(self,start,b,p,r):
        self.gq[:b].set(self.q[start:start+b])
        ids=cp.empty((b,r),dtype='i8')
        approx=cp.empty((b,r),dtype='f4')
        check(self.lib,self.lib.ivf_search(self.handle,p,b,r,self.gq.data.ptr,ids.data.ptr,approx.data.ptr))
        return ids,approx

    def tune(self):
        probes=([8,12,16,20,24,32,40,64,96] if self.count==1 else [40,80,120,160,200,240,320,400,560,800])
        log=[]
        picked={}
        for p in probes:
            for r in (10,16,32,64,256):
                ids=[]; approx=[]
                for i in range(0,256,32):
                    rows,score=self.search(i,32,p,r)
                    ids.append(rows.get()); approx.append(score.get())
                ids=np.concatenate(ids); approx=np.concatenate(approx)
                assert (ids>=0).all() and (ids<self.count*N).all()
                x=self.raw.reshape(-1,D)[ids].astype('f4')
                exact=np.sum((x-self.q[:256,None,:])**2,axis=2)
                top=lambda d: np.take_along_axis(ids,np.argsort(d,axis=1)[:,:10],axis=1)
                fixed=recall(top(exact),self.truth[:256])
                approx_rec=recall(ids[:,:10],self.truth[:256])
                row={'probes':p,'R':r,'exact':fixed,'codes':approx_rec}
                if r>=16:
                    kth=np.partition(exact[:,:10],9,axis=1)[:,9]
                    mask=(approx<=kth[:,None]+.002)
                    mask[:,:10]=True
                    # All shortlisted candidates on an already purchased page are scored.
                    for j in range(256):
                        mask[j]|=np.isin(ids[j]//4,ids[j,mask[j]]//4)
                    row['feedback']=recall(top(np.where(mask,exact,np.inf)),self.truth[:256])
                log.append(row)
                for mode,hit in [('vram',approx_rec),('fixed',fixed),('hbf-256',fixed),('hbf-feedback',row.get('feedback',0)),('feedback-256',row.get('feedback',0))]:
                    if (mode=='vram' and r!=10) or (mode in ('hbf-256','feedback-256') and r!=256):continue
                    if hit>=TARGET+.007 and mode not in picked:
                        picked[mode]=(p,r)
            if len(picked)==5: break
        if len(picked)!=5: raise RuntimeError(str((picked,log[-5:])))
        print('calibration',picked,flush=True)
        self.params=picked
        (S/'results'/f'{self.count}m.cal.json').write_text(json.dumps(dict(grid=log,picked=picked),indent=2))

    def request(self,start,b,mode):
        p,r=self.params.get(mode,self.params['fixed'])
        before=clock()
        dev,score=self.search(start,b,p,r)
        if mode=='vram':
            ans=dev[:,:10].get()
            return (clock()-before)/1e6,ans,0,0
        if mode=='vram-exact':
            exact=cp.empty((b,r),dtype='f4')
            slots=dev.astype('i4')
            self.l2((r,b),(32,),(self.device_corpus,slots,self.gq,exact,np.int32(r)))
            ans=cp.take_along_axis(dev,cp.argsort(exact,axis=1)[:,:10],axis=1).get()
            return (clock()-before)/1e6,ans,0,0
        ids=dev.get()
        feedback=mode in ('hbf-feedback','feedback-256','hbf-feedback-all')
        approx=score.get() if feedback else None
        is_hbf=mode.startswith('hbf') or mode=='feedback-256'
        # One controller window per batch. Line buffers persist across waves.
        if is_hbf:self.hbf.reset(False)
        page=ids//4
        exact=cp.full((b,r),cp.inf,'f4')
        media_ns=0
        remove_ns=0
        pages_count=0

        if mode=='dram':
            # Host DRAM supports a compact vector gather, independent of NAND pages.
            vectors=self.host.reshape(-1,D)[:b*r]
            vectors[:]=self.raw.reshape(-1,D)[ids.ravel()]
            self.stage.reshape(-1,D)[:b*r].set(vectors)
            slots=cp.arange(b*r,dtype='i4')
            self.l2((r,b),(32,),(self.stage,slots,self.gq,exact,np.int32(r)))
            ans=cp.take_along_axis(dev,cp.argsort(exact,axis=1)[:,:10],axis=1).get()
            return (clock()-before)/1e6,ans,0,0

        def wave(request,previous=None):
            nonlocal media_ns,remove_ns,pages_count
            unique=np.unique(page[request]).astype('i4')
            if previous is not None: unique=np.setdiff1d(unique,previous,assume_unique=True)
            n=len(unique)
            if not n:return unique
            # Score every candidate sharing a fetched page, including other queries.
            loc=np.searchsorted(unique,page)
            hit=(loc<n)&(unique[np.minimum(loc,n-1)]==page)
            slots=np.where(hit,loc*4+(ids%4),-1).astype('i4')
            gsl=cp.asarray(slots)
            pages_count+=n
            if is_hbf:
                self.stream.synchronize()
                t=clock()
                counts=(ct.c_uint64*2)()
                media_ns+=self.hbf.estimate(unique.ctypes.data,n,counts)/1000
                self.host[:n]=self.raw[unique]
                self.stage[:n].set(self.host[:n])
                self.stream.synchronize()
                remove_ns+=clock()-t
            else:
                if mode=='nvme':
                    err=self.disk.disk_read(unique.ctypes.data,n,self.host.ctypes.data)
                    if err:raise OSError(err,os.strerror(err))
                else:self.host[:n]=self.raw[unique]
                self.stage[:n].set(self.host[:n])
            self.l2((r,b),(32,),(self.stage,gsl,self.gq,exact,np.int32(r)))
            return unique

        if feedback:
            seed=np.zeros((b,r),bool);seed[:,:10]=True
            previous=wave(seed)
            kth=cp.partition(exact,9,axis=1)[:,9].get()
            promising=approx<=kth[:,None]+.002
            prioritized=wave(promising,previous)
            if mode=='hbf-feedback-all':
                wave(np.ones((b,r),bool),np.union1d(previous,prioritized))
                assert pages_count==np.unique(page).size
        else:wave(np.ones((b,r),bool))
        rank=cp.argsort(exact,axis=1)[:,:10]
        ans=cp.take_along_axis(dev,rank,axis=1).get()
        ns=clock()-before-remove_ns+media_ns
        return ns/1e6,ans,pages_count,media_ns/1e6

    def measure(self,b,mode):
        # Untimed priming touches all DRAM pages ahead of the measured sweeps.
        self.request(0,b,mode)
        self.request(128,b,mode)
        times=[];outputs=[];pages=[];media=[];hits=[]
        for rep in range(2):
            for i in range(256,len(self.q),b):
                ms,ans,n,io=self.request(i,b,mode)
                times.append(ms);pages.append(n/b);media.append(io)
                if rep==0:
                    outputs.append(ans)
                    hits.extend((ans[:,:,None]==self.truth[i:i+b,None,:]).any(1).mean(1).tolist())
        self.memory()
        result=dict(n=self.count,b=b,mode=mode,params=self.params.get(mode,self.params['fixed']),
                    ms=times,pages=float(np.mean(pages)),media_ms=float(np.mean(media)),
                    recall=recall(np.concatenate(outputs),self.truth[256:]),hits=hits,peak=self.peak)
        path=S/'results'/f'{self.count}m.{mode}.{b}.json'
        path.write_text(json.dumps(result))
        print(self.count,mode,b,round(np.mean(times),3),round(result['recall'],4),round(result['pages'],2),flush=True)

    def run(self):
        self.memory()
        # Force raw payload residency for DRAM, independent of prior OS cache state.
        assert np.isfinite(float(self.raw[:,0,0].astype('f8').sum()))
        self.tune()
        for b in [1,8,32,64,128]:
            for mode in MODES:self.measure(b,mode)
        self.disk.disk_close()
        self.lib.ivf_close(self.handle)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('count',type=int)
    ap.add_argument('--vram-exact',action='store_true')
    ap.add_argument('--only',choices=MODES)
    args=ap.parse_args()
    ep=Bench(args.count)
    if args.vram_exact or args.only:
        mode='vram-exact' if args.vram_exact else args.only
        if args.vram_exact:ep.device_corpus=cp.asarray(ep.raw)
        ep.params=json.loads((S/'results'/f'{args.count}m.cal.json').read_text())['picked']
        for b in [1,8,32,64,128]:ep.measure(b,mode)
        ep.disk.disk_close()
        ep.lib.ivf_close(ep.handle)
    else:ep.run()
