"""Out-of-core IVF-RaBitQ with resident sign codes and paged long codes."""
import ctypes as ct
import json
import os
import shutil
import sys
from pathlib import Path
from time import perf_counter_ns as now
import cupy as cp
import numpy as np
from bench import Bench, WORK, ROOT, REF, S
from prepare import ivf_file_arrays
from run import recall
from service import OUT, DISK, measure

class Spill(Bench):
    def __init__(self,count,library=None):
        tag=f'{count}m'
        super().__init__(count,index=WORK/f'{tag}.short.bin',library=library or OUT/'serve.so',disk_path=DISK/f'{tag}.f16')
        self.rows=count*1_000_000
        self.hot_rows=min(6_500_000,self.rows//2)
        self.ext=np.memmap(WORK/f'{tag}.refine.pages','u1','r',shape=(self.rows//8,4096))
        self.hot=cp.asarray(self.ext[:self.hot_rows//8])
        self.rot=cp.asarray(ivf_file_arrays(REF)[2])
        self.cent=cp.asarray(np.load(WORK/f'{tag}.centers.npy'))
        self.norm=cp.sum(self.cent*self.cent,axis=1)
        self.decoder=cp.RawKernel(Path(__file__).with_name('refine.cu').read_text(),'refine',options=('-std=c++11',))
        # Separate native AIO context for compressed pages and exact pages.
        disk_path=OUT/'code_disk.so'
        if not disk_path.exists():shutil.copyfile(S/'disk.so',disk_path)
        self.reader=ct.CDLL(str(disk_path));self.reader.disk_open.argtypes=[ct.c_char_p]
        self.reader.disk_read.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
        rc=self.reader.disk_open(bytes(DISK/f'{tag}.refine.pages'))
        if rc:raise OSError(rc,os.strerror(rc))
        self.k=512
        self.mode='hbf-256'
        self.memory()

    def search(self,start,b,p,r):
        ids,_=super().search(start,b,p,self.k)
        if hasattr(self,'shorttrace'):
            ids=self.shorttrace[start:start+b]
        host=ids.get()
        assert host.min()>=0 and host.max()<self.rows
        cold=host>=self.hot_rows
        pages,inv=np.unique(host[cold]//8,return_inverse=True)
        pages=pages.astype('i4')
        n=len(pages); self.code_pages=n
        loc=np.zeros(host.shape,'i4')
        loc[cold]=8*inv+host[cold]%8
        self.adjust=0.;self.code_ms=0.
        # Limit chunk size to the preallocated exact-page buffer.
        if n>len(self.host):raise ValueError(f'{n} cold pages exceed staging buffer')
        if self.mode=='nvme':
            err=self.reader.disk_read(pages.ctypes.data,n,self.host.ctypes.data)
            if err:raise OSError(err,os.strerror(err))
            self.stage[:n].set(self.host[:n])
        elif n:
            self.stream.synchronize()
            t=now()
            counts=(ct.c_uint64*2)()
            adr=pages+self.rows//4
            self.hbf.reset(False)
            self.code_ms=self.hbf.estimate(adr.ctypes.data,n,counts)/1e9
            self.host[:n].view('u1').reshape(n,4096)[:]=self.ext[pages]
            self.stage[:n].set(self.host[:n])
            self.stream.synchronize()
            self.adjust=self.code_ms-(now()-t)/1e6
        u=self.gq[:b]@self.rot
        sc=cp.maximum(cp.max(cp.abs(u),axis=1)/cp.float32(127.),cp.float32(1e-12))
        packed=cp.rint(u/sc[:,None]).astype('i1').view('i4')
        dc=self.norm[None,:]-2*(u@self.cent.T)
        scores=cp.empty(host.shape,'f4')
        self.decoder(((self.k+3)//4,b),(128,),(ids,cp.asarray(loc),self.hot,self.stage,u,packed,sc,dc,
                           np.int32(len(self.cent)),cp.sum(u,axis=1),cp.sum(self.gq[:b]**2,axis=1),
                           np.int32(self.k),np.int32(self.hot_rows),scores))
        ix=cp.argsort(scores,axis=1)[:,:r]
        result=cp.take_along_axis(ids,ix,axis=1),cp.take_along_axis(scores,ix,axis=1)
        if hasattr(self,'frozen_final'):
            return tuple(a[start:start+b] for a in self.frozen_final)
        return result

    def freeze_short(self,p):
        file=OUT/f'{self.count}m.p{p}.k{self.k}.short.npy'
        if not file.exists():
            rows=[Bench.search(self,i,4,p,self.k)[0].get() for i in range(0,1280,4)]
            np.save(file,np.concatenate(rows))
        self.shorttrace=cp.asarray(np.load(file))
        final=OUT/f'{self.count}m.p{p}.k{self.k}.final.npz'
        if not final.exists():
            labels=[];scores=[]
            for i in range(0,1280,4):
                a,s=self.search(i,4,p,256)
                labels.append(a.get());scores.append(s.get())
            np.savez(final,ids=np.concatenate(labels),scores=np.concatenate(scores))
        with np.load(final) as f:
            self.frozen_final=(cp.asarray(f['ids']),cp.asarray(f['scores']))

    def request(self,start,b,mode):
        self.mode=mode
        ms,ids,n,io=super().request(start,b,mode)
        return ms+self.adjust,ids,n,io+self.code_ms

def tune(ep):
    path=OUT/f'{ep.count}m.spillcal.json'
    if path.exists():return json.loads(path.read_text())['selected']
    records=[]
    for k in (512,1024,2048):
        ep.k=k
        for p in ([20,32,48,64] if ep.count==1 else [320,480,600,720,900,1200]):
            ep.params={'fixed':(p,256)}
            answers=[ep.request(i,4,'hbf-256')[1] for i in range(0,256,4)]
            hit=recall(np.concatenate(answers),ep.truth[:256])
            records.append([k,p,hit])
            print('calibration',records[-1],flush=True)
            if hit>=.957:
                path.write_text(json.dumps(dict(grid=records,selected=[k,p])))
                return k,p
    raise RuntimeError(str(records))

if __name__=='__main__':
    ep=Spill(int(sys.argv[1]))
    ep.k,p=tune(ep)
    ep.freeze_short(p)
    for mode in sys.argv[2:] or ('hbf-256','hbf-feedback-all','nvme'):
        for b in (1,2,4,8,16,32):
            measure(ep,mode,b,p)
