"""Measure the original strict IVF/RaBitQ GPU implementation between actual page-credit boundaries."""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from phase_trace import FixturePages, SyncTrace
from service import OUT, small, freeze
from spill import Spill

ROOT = Path('build/cube_scale/stages')
MODES = {'fixed': 'hbf-256', 'feedback': 'hbf-feedback-all'}
CLOCK = time.perf_counter_ns


class AddressCapture:
    def __init__(self):
        self.calls = []

    def reset(self, cold):
        pass

    def estimate(self, ptr, n, stats):
        self.calls.append(np.ctypeslib.as_array((ctypes.c_int32*n).from_address(ptr)).copy())
        return 0  # Physical media is simulated from these same addresses in the cube replay.


class Monitor:
    def __init__(self):
        self.close = threading.Event()
        self.samples = []
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        while not self.close.is_set():
            output = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'], text=True)
            pids = tuple(int(s.strip()) for s in output.splitlines() if s.strip())
            self.samples.append((CLOCK(),sum(pid!=os.getpid() for pid in pids)))
            self.close.wait(.20)

    def wait_idle(self):
        while len(self.samples)<4 or any(n for _,n in self.samples[-4:]):
            time.sleep(.15)

    def finish(self):
        self.close.set()
        self.th.join()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sample(ep,b,start,name):
    ep.hbf.calls.clear()
    ep.stream.stamps.clear()
    t0=CLOCK()
    service,ids,page_count,_ = ep.request(start,b,MODES[name])
    t1=CLOCK()
    pages = list(ep.hbf.calls)
    boundaries = [t0,*ep.stream.stamps,t1]
    if len(boundaries)!=2*len(pages)+2:
        raise ValueError((start,name,len(boundaries),len(pages)))
    compute = np.diff(boundaries)[::2] / 1e6
    assert np.all(compute>0)
    return ids,pages,compute,page_count,service


def export(ep,b,name,rows,final,short,gold,metadata,foreign_samples):
    n=ep.count
    width=(n==30)+(1 if name=='fixed' else 3)
    batches=1024//b
    gpu=np.zeros((batches,width+1),'f8')
    bounds=np.empty((batches,width,2),'i8')
    roles=np.full((batches,width),-1,'i1')
    kinds=np.ones(width,'i4')
    if n==30:kinds[0]=0
    hits=ordered=total=0
    flat=[]
    errors=[]
    for i,(ids,pages,compute,page_count,ref_ms) in enumerate(rows):
        start=256+i*b
        ref=gold[i*b:(i+1)*b]
        np.testing.assert_array_equal(np.sort(ids,axis=1),np.sort(ref,axis=1))
        ordered+=int((ids==ref).all(axis=1).sum())
        hits+=int((ids[:,:,None]==ep.truth[start:start+b,None,:]).any(1).sum())
        if n==30:
            s=short[start:start+b]
            expected=np.unique(s[s>=ep.hot_rows]//8)+ep.rows//4
            np.testing.assert_array_equal(pages[0],expected)
        raw=pages[int(n==30):]
        indices=final[start:start+b]
        unq=np.unique(indices//4)
        np.testing.assert_array_equal(np.sort(np.concatenate(raw)),unq)
        assert page_count==len(unq)
        if name=='feedback':
            np.testing.assert_array_equal(raw[0],np.unique(indices[:,:10]//4))
        # Empty waves in Bench.request return before the boundary. Fold all intervening
        # real GPU/software work into the next stage, pad missing page waves at the tail.
        nw=len(pages)
        assert 0<nw<=width
        gpu[i,:nw]=compute[:-1]
        gpu[i,-1]=compute[-1]
        for k in range(width):
            length=len(pages[k]) if k<nw else 0
            bounds[i,k]=[total,total+length]
            if length:
                flat.append(pages[k])
                roles[i,k]=0 if n==30 and k==0 else (1 if k==int(n==30) else 2)
            total+=length
        errors.append(compute.sum()-ref_ms)
    assert len(rows)==batches and hits>0
    ep.memory()
    staged=int(ep.stage.nbytes)
    # Each coroutine reuses its own segment of the page staging allocation across all
    # waves. A larger number of slots can allocate any shortfall from remaining VRAM.
    maximum_pages=int(np.diff(bounds,axis=2).max())
    slot_bytes=maximum_pages*4096
    shortlist=512 if n==30 else 256
    # Bound retained query, short/final IDs, distances and index lists. The GPU/software
    # executor is serial, so large transient IVF workspaces are shared across all slots.
    meta_bytes=b*(512*4+shortlist*32+256*64)
    info=dict(n=n,b=b,mode=name,gpu_ms=gpu,wave_offsets=bounds,
              pages=np.concatenate(flat).astype('i4'),kinds=kinds,role=roles,
              recall=hits/10240,exact_set_rows=1024,exact_order_rows=ordered,
              ids_sha256=metadata['ids_sha256'],peak_gib=ep.peak/(1<<30),
              max_slot_page_buffer_bytes=slot_bytes,stage_buffer_bytes=staged,
              slot_metadata_bytes=meta_bytes,physical_bytes_per_page=4096,nprobe=metadata['p'],
              gpu_budget_gib=7.,accounting_error_ms=np.asarray(errors),
              max_wave_pages=maximum_pages,foreign_samples=foreign_samples,clock='GPU/software boundaries; media off-clock')
    path=ROOT/f'{n}m.{name}.b{b}.npz'
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as dest:np.savez(dest,**info)
    tmp.replace(path)
    print(n,b,name,'mean gpu ms',round(gpu.sum(1).mean(),3),'peak',round(info['peak_gib'],3),
          'recall',info['recall'],'ordered',ordered,'waves',[round(x,1) for x in np.diff(bounds,axis=2).mean(0).ravel()],
          'checks',foreign_samples,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int,choices=(1,10,30))
    p.add_argument('--batch',type=int,nargs='+')
    args=p.parse_args()
    n=args.size
    batches=args.batch or ([4,8,2,16,1,32] if n==30 else [16,8,32,4,64,2,128,1])
    ROOT.mkdir(exist_ok=True,parents=True)
    monitor=Monitor()
    monitor.wait_idle()
    ep=Spill(n) if n==30 else small(n)
    probe={1:20,10:200,30:480}[n]
    ep.params={'fixed':(probe,256)}
    if n==30:
        ep.k=512
        ep.freeze_short(probe)
        short=np.load(OUT/f'{n}m.p{probe}.k512.short.npy')
        source=OUT/f'{n}m.p{probe}.k512.final.npz'
        ep.ext=FixturePages(ep.ext,np.unique(short[short>=ep.hot_rows]//8))
    else:
        freeze(ep,1,probe)
        short=None
        source=OUT/f'{n}m.p{probe}.shared.npz'
    with np.load(source) as f:final=f['ids']
    ep.raw=FixturePages(ep.raw,np.unique(final//4))
    gold=np.load(OUT/f'{n}m.strict.answers.npy')
    metadata=dict(n=n,p=probe,ids_sha256=digest(final),top10_sha256=digest(gold),
                  short_sha256=digest(short) if short is not None else None,held_out=1024)
    (ROOT/f'{n}m.manifest.json').write_text(json.dumps(metadata,indent=2))
    ep.stream=SyncTrace(ep.stream)
    ep.hbf=AddressCapture()
    for b in batches:
        if all((ROOT/f'{n}m.{name}.b{b}.npz').exists() for name in MODES):continue
        for _ in range(2):
            for start in range(0,64,b):
                for name in MODES:sample(ep,b,start,name)
        while True:
            monitor.wait_idle()
            last=len(monitor.samples)
            ep.peak=0
            ep.memory()
            output={name:[] for name in MODES}
            for idx,start in enumerate(range(256,1280,b)):
                names=list(MODES)
                if idx%2:names.reverse()
                for name in names:output[name].append(sample(ep,b,start,name))
            checks=monitor.samples[last:]
            if not any(c for _,c in checks): break
            print('retaking',n,b,'foreign GPU activity',flush=True)
        for name in MODES:export(ep,b,name,output[name],final,short,gold,metadata,len(checks))
    monitor.finish()

if __name__=='__main__':main()
