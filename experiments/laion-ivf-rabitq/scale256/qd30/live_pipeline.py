"""Execute the original CUDA request as resumable stages on the shared HBF event clock."""
import copy
import ctypes as ct
import json
import os
import subprocess
import threading
import time
import sys
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np
from greenlet import getcurrent, greenlet

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'stronghbf'))
from replay import Measures, PS_MS, SEEDS, arrivals, trace
from phase_trace import FixturePages
from service import OUT
from spill import Spill

WORK=Path('build/qd30')
CB=ct.CFUNCTYPE(ct.c_int64,ct.c_int,ct.c_int,ct.c_int,ct.c_int)
B=4


class Slot:
    """Each coroutine owns its query and page buffers; all run on the same CUDA stream."""
    def __init__(self,base,index,data,expected):
        ep=self.ep=copy.copy(base)
        ep.gq=cp.empty((B,512),'f4')
        span=B*512
        ep.stage=base.stage[index*span:(index+1)*span]
        ep.host=base.host[index*span:(index+1)*span]
        self.data=data
        self.expected=expected
        self.thread=None
        self.stream=base.stream
        ep.stream=ep.hbf=self

    def synchronize(self):
        self.stream.synchronize()
        self.sync_count+=1
        self.boundary_ns=perf_counter_ns()
        if self.sync_count in (2,4):
            # Fixture materialization and its H2D copy have completed off clock.
            self.start_ns=self.boundary_ns

    def reset(self,cold):
        pass

    def estimate(self,ptr,n,counts):
        elapsed=self.boundary_ns-self.start_ns
        kind={1:'code',3:'raw'}[self.sync_count]
        offsets=self.data[kind+'_offsets']
        expected=self.data[kind+'_pages'][offsets[self.row]:offsets[self.row+1]]
        actual=np.ctypeslib.as_array((ct.c_int*n).from_address(ptr))
        if not np.array_equal(actual,expected):
            raise RuntimeError(f'{kind} addresses changed at batch {self.row}')
        getcurrent().parent.switch(1000*elapsed)
        # The C++ controller has serviced the submitted pages before resumption.
        return 0

    def run(self):
        self.start_ns=perf_counter_ns()
        _,ids,_,_=self.ep.request(256+B*self.row,B,'hbf-256')
        elapsed=perf_counter_ns()-self.start_ns
        if self.sync_count!=4 or not np.array_equal(ids,self.expected[B*self.row:B*(self.row+1)]):
            raise RuntimeError('stage boundaries or final Top-10 differ')
        return 1000*elapsed

    def step(self,job,row,step):
        if step==0:
            assert self.thread is None or self.thread.dead
            self.job=job;self.row=row;self.sync_count=0
            self.thread=greenlet(self.run)
        assert self.job==job and self.row==row and self.sync_count==2*step-(step>0)
        result=self.thread.switch()
        assert self.thread.dead==(step==2) and result>0
        return result


def trial(slots,entry,d,qd,workers,mode,rate,seed,seconds):
    stamps,rows=arrivals(B,rate,seed,seconds)
    trim=len(rows)//5
    cut=int(stamps[trim-1,-1])
    done=np.empty(len(rows),dtype='i8')
    ready=np.ascontiguousarray(stamps[:,-1])
    m=Measures()
    errors=[]
    stage_totals=np.zeros(3)
    @CB
    def callback(index,job,row,step):
        try:
            dt=slots[index].step(job,row,step)
            stage_totals[step]+=dt/PS_MS
            return dt
        except BaseException as exc:
            errors.append(exc)
            return -1
    rc=entry(*(x.ctypes.data for x in (d['gpu'],d['code_pages'],d['code_offsets'],d['raw_pages'],d['raw_offsets'])),
             len(rows),workers,qd,mode,0,ready.ctypes.data,rows.ctypes.data,done.ctypes.data,
             cut,ct.byref(m),callback)
    if errors:raise errors[0]
    if rc:raise RuntimeError(f'scheduler rc {rc}')
    delay=(done[trim:,None]-stamps[trim:])/PS_MS
    elapsed=int(done.max())-cut
    qps=delay.size*1000*PS_MS/elapsed
    offered=delay.size*1000*PS_MS/(stamps[-1,-1]-cut)
    mean=float(delay.mean());late=float(delay[len(delay)//2:].mean())
    return dict(qd=qd,workers=workers,mode=mode,rate=rate,seed=seed,b=B,seconds=seconds,
                completed_qps=qps,mean_ms=mean,late_mean_ms=late,p99_ms=float(np.percentile(delay,99)),
                offered_actual=offered,tier_GBps=m.reads*4096*1000/elapsed,
                gpu_sw_busy=m.gpu/elapsed,media_busy=m.media/elapsed,dual_wall=m.dual/elapsed,
                dual_in_media=m.dual/max(1,m.media),stages_ms=(stage_totals/len(rows)).tolist(),
                passed=bool(max(mean,late)<=10 and qps>=.975*offered and max(m.gpu,m.media)<elapsed))


class DeviceMonitor:
    def __init__(self):
        self.samples=[]
        self.closed=threading.Event()
        self.worker=threading.Thread(target=self.run,daemon=True)
        self.worker.start()

    def run(self):
        while not self.closed.is_set():
            out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
            others=sorted(int(p) for p in out.split() if int(p)!=os.getpid())
            self.samples.append((time.monotonic(),others))
            self.closed.wait(.6)

    def idle(self):
        while len(self.samples)<5 or any(p for _,p in self.samples[-5:]):
            time.sleep(.4)


def main():
    monitor=DeviceMonitor()
    monitor.idle()
    base=Spill(30);base.k=512;base.params={'fixed':(480,256)};base.freeze_short(480)
    short=np.load(OUT/'30m.p480.k512.short.npy')
    with np.load(OUT/'30m.p480.k512.final.npz') as f:final=f['ids']
    base.ext=FixturePages(base.ext,np.unique(short[short>=base.hot_rows]//8))
    base.raw=FixturePages(base.raw,np.unique(final//4))
    expected=np.load(OUT/'30m.strict.answers.npy');d=trace(B)
    slots=[Slot(base,i,d,expected) for i in range(2)]
    entry=ct.CDLL(str((WORK/'live.so').resolve())).simulate_live
    entry.argtypes=[ct.c_void_p]*5+[ct.c_int]*5+[ct.c_void_p]*3+[ct.c_int64,ct.POINTER(Measures),CB]
    entry.restype=ct.c_int
    for mode in (0,3):
        trial(slots,entry,d,256,2,mode,520,7017,.5)
    if '--smoke' in sys.argv:
        print('Checked live pre/code/post/raw/rerank for both schedulers.',flush=True)
        return
    records=[]
    crossed='--cross' in sys.argv
    def test(qd,w,mode,rate,seeds=SEEDS):
        pair=[]
        for seed in seeds:
            while True:
                monitor.idle()
                before=len(monitor.samples)
                t=trial(slots,entry,d,qd,w,mode,rate,seed,8.)
                seen=sorted({pid for _,pids in monitor.samples[before:] for pid in pids})
                if not seen:
                    t['gpu_occupancy_samples']=len(monitor.samples)-before
                    break
                with (WORK/'pipeline-shared-windows.jsonl').open('a') as out:
                    out.write(json.dumps(dict(**t,other_gpu_pids=seen))+'\n')
                print('retry shared GPU window',seen,rate,seed,flush=True)
            records.append(t);pair.append(t)
            base.memory()
            assert base.peak<7*2**30
            path=WORK/('pipeline-cross.json' if crossed else 'pipeline-live.json')
            tmp=path.with_suffix('.part')
            tmp.write_text(json.dumps(dict(peak_gib=base.peak/2**30,recall=float(d['recall']),rows=records),indent=2))
            tmp.replace(path)
            print(qd,w,mode,rate,seed,round(t['completed_qps'],1),round(t['mean_ms'],2),t['passed'],flush=True)
        return all(r['passed'] for r in pair)
    if crossed:
        # Reverse policy order between seeds to reduce the effect of clock drift.
        for seed,order in zip(SEEDS,((3,0),(0,3))):
            for mode in order:
                test(256,2,mode,680,[seed])
        monitor.closed.set()
        return
    for mode in (0,3):
        success=test(256,2,mode,520)
        if not success:test(256,2,mode,450)
        else:
            if test(256,2,mode,620):test(256,2,mode,680)
    test(256,1,0,520)
    monitor.closed.set()

if __name__=='__main__':main()
