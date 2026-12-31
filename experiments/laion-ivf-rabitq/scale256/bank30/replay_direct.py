"""Per-arrival GPU endpoint A/B with real asynchronous bank selection and physical-page replay."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from replay import OUT, SEEDS, online, oracle_records, publish, save_npz
from kernel_bank import NativeBank

class Endpoint:
    def __init__(self):
        self.ep=online.Endpoint(kernel_options=dict(nvcc=True,fast_reset=True,epilogue=True))
        self.ep.publisher.close()
        self.pub=NativeBank()
        assert self.ep.publisher.library==self.pub.library
        self.ep.publisher=self.pub.original

    def call(self,row,mode):
        b=self.ep.bench
        b.stream.stamps.clear()
        b.hbf.calls.clear()
        start=clock()
        self.pub.begin(mode)
        _,answer,_,_=b.request(256+4*int(row),4,"hbf-256")
        end=clock()
        observed=self.pub.end()
        c0,c1,r0,r1=b.stream.stamps
        phase=np.array([c0-start,r0-c1,end-r1],dtype="i8")
        assert np.array_equal(answer,self.ep.gold[row*4:row*4+4])
        for v,need in zip(b.hbf.calls,(self.ep.cold[row],self.ep.raw[row]),strict=True):
            np.testing.assert_array_equal(v,need)
        if mode=="legacy":
            pages,t=observed
            credit=None
        else:
            policy=observed[mode]
            pages=policy['page']
            t=policy['ready']
            raw=self.pub.credit
            credit=events(raw['page'],raw['ready_ns'].astype('i8')+self.pub.original.offset_ns-start)
            assert len(pages)==len(credit[0])
        pages,ts=events(pages,t.astype("i8")-start)
        return phase,pages,ts,credit


def events(p,t):
    p=np.asarray(p,dtype='i4')
    t=np.asarray(t,dtype='i8')
    assert len(p)==len(t)==len(np.unique(p)) and np.all(t>=0)
    order=np.argsort(t,kind='stable')
    return p[order],t[order]


def capture(ep,rate,seed,monitor,mark):
    arrival,rows=online.arrivals(4,rate,seed,256,8.)
    arms={"incremental":[],"bank":[],"legacy":[],"bank_drop_late":[]}
    ep.pub.original.calibrate_clock()
    hint_cost=[]
    for i,row in enumerate(rows):
        if i%64==0 and any(v for _,v in monitor.samples[mark:]):
            raise SystemExit(75)
        pair={}
        for mode in (("legacy","bank") if (i+(seed==84519))%2==0 else ("bank","legacy")):
            pair[mode]=ep.call(row,mode)
        old,op,ot,_=pair["legacy"]
        bank,p,t,(cp,ct)=pair["bank"]
        assert (not len(ot) or ot.max()<=old[0]) and (not len(ct) or ct.max()<=bank[0])
        # Keep actual legacy GPU timing and the matched run's credit set. Align its
        # progress timestamps to legacy's measured interval. No future pages enter this arm.
        matched=np.rint(ct*(old[0]/bank[0])).astype('i8')
        arms["incremental"].append((old,cp,matched,0))
        arms["legacy"].append((old,op,ot,0))
        late=np.flatnonzero(t>bank[0])
        lag=max(0,int(t[-1])-int(bank[0])) if len(t) else 0
        hint_cost.append((len(late),lag))
        # For strict equality all physical credits commit before opening the cold gate.
        strict=bank.copy();strict[0]+=lag
        arms["bank"].append((strict,p,t,0))
        early=t<=bank[0]
        arms["bank_drop_late"].append((bank,p[early],t[early],0))
    return arrival,rows,arms,np.array(hint_cost)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rates",nargs="+",type=int,default=[760])
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--out",type=Path,default=OUT/"direct")
    opt=p.parse_args()
    dst=opt.out
    dst.mkdir(parents=True,exist_ok=True)
    with (online.DATA/"30m.gpu.lock").open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        mon=online.Monitor()
        try:
            mon.wait_idle()
            ep=Endpoint()
            for j in range(16):
                for arm in ("bank","legacy"):ep.call(j,arm)
            for rate in opt.rates:
                for seed in opt.seeds:
                    done=dst/f"r{rate}.s{seed}.complete.json"
                    if done.exists():continue
                    mark=len(mon.samples)
                    before=clock();load=os.getloadavg()
                    arr,rows,arms,lag=capture(ep,rate,seed,mon,mark)
                    if any(v for _,v in mon.samples[mark:]):raise SystemExit(75)
                    ep.ep.bench.memory()
                    gpu_ended=clock()
                    m=dict(rate=rate,seed=seed,rows=len(rows),gpu_samples=len(mon.samples)-mark,
                           max_vram_gib=ep.ep.bench.peak/2**30,foreign_gpu_count=0,entry_load=load,
                           exit_load=os.getloadavg(),capture_seconds=(gpu_ended-before)/1e9,
                           mean_hints_after_gate=lag[:,0].mean(),mean_commit_lag_us=lag[:,1].mean()/1e3,
                           fraction_batch_with_late=bool(len(lag)) and np.mean(lag[:,0]>0),
                           timer_bound_ns=ep.pub.original.clock_width_ns)
                    raw=dict(rows=rows,arrival_ms=arr,gpu_commit_lag_ns=lag[:,1],late_hint_count=lag[:,0])
                    for arm,records in arms.items():
                        raw[arm+"_phase_ns"]=np.stack([r[0] for r in records])
                        raw[arm+"_pages"]=np.concatenate([r[1] for r in records])
                        raw[arm+"_times_ns"]=np.concatenate([r[2] for r in records])
                        raw[arm+"_offsets"]=np.r_[0,np.cumsum([len(r[1]) for r in records])]
                    save_npz(dst/f"r{rate}.s{seed}.capture.npz",raw)
                    for arm in ("oracle_cap","oracle_exact"):
                        arms[arm]=oracle_records(arms["incremental"],rows,arm=="oracle_exact")
                    for arm,r in arms.items():
                        budget=r if arm=="legacy" else arms["incremental"]
                        publish(dst,arm,rate,seed,rows,arr,budget,r)
                    done.write_text(json.dumps(m,default=lambda v:v.item(),indent=2)+"\n")
                    print(done.name,m["max_vram_gib"],flush=True)
        finally:mon.finish()


if __name__=="__main__":main()
