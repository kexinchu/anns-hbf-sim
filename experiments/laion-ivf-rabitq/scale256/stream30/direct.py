"""Re-execute each GPU request; issue its observed prefix pages on the shared HBF clock."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cube_scale"))
from stages import AddressCapture, Monitor
from phase_trace import SyncTrace
from spill import Spill

import media
from direct_fixture import HostPages
from experiment import arrivals
from prefix import PrefixSearch
import workload

OUT=Path("build/stream30/live")


class Publications:
    def __init__(self, chunk, policy):
        self.chunk, self.policy=chunk,policy
        self.pages=[]
        self.stamps=[]
        self.final=None

    def append(self,ids):
        s=len(self.pages)
        C=480//self.chunk
        self.pages.append(workload.speculative(ids,self.policy!="code_only")
                          if workload.enabled(self.policy,s,C) else None)
        self.stamps.append(clock())
        self.final=ids


class Endpoint:
    def __init__(self):
        self.scan=PrefixSearch(workload.STRICT/"serve.so")
        self.base=base=Spill(30)
        self.scan.handle=base.handle
        base.k=512
        base.params={"fixed":(480,256)}
        base.freeze_short(480)
        short=np.load(workload.STRICT/"30m.p480.k512.short.npy")
        self.short=short[256:]
        self.gold=np.load(workload.STRICT/"30m.strict.answers.npy")
        base.ext=HostPages("cold")
        base.raw=HostPages("raw")
        base.stream=SyncTrace(base.stream)
        base.hbf=AddressCapture()

    def configure(self,b,chunk,policy):
        self.b,self.chunk,self.policy=b,chunk,policy
        self.scan.bind(policy!="monolithic")
        if policy!="monolithic":
            self.scan.search(self.base.q[256:256+b],chunk)
        for row in (0,1,2):
            self.run(row)

    def run(self,row):
        b,base,scan=self.b,self.base,self.scan
        cols=Publications(self.chunk,self.policy)
        scan.intermediate=cols
        scan.times=[]
        scan.accounting=0
        scan.error=None
        base.stream.stamps.clear()
        base.hbf.calls.clear()
        start=clock()
        _,out,_,_=base.request(256+row*b,b,"hbf-256")
        stop=clock()
        if scan.error:
            raise scan.error
        cold0,cold1,raw0,raw1=base.stream.stamps
        # The last block must finish its native call and materialize the
        # definitive cold-code page map before the demand gate becomes runnable.
        pre=np.diff([start,*cols.stamps[:-1],cold0]) / 1.e6
        pre[-1]-=scan.accounting/1.e6
        elapsed=np.r_[pre,(raw0-cold1)/1.e6,(stop-raw1)/1.e6]
        assert (elapsed>0).all()
        cold,raw=base.hbf.calls
        assert np.array_equal(out,self.gold[row*b:(row+1)*b])
        if self.policy=="monolithic":
            spec=[None,None,None]
        else:
            assert len(cols.pages)==480//self.chunk
            spec=cols.pages+[np.empty(0,dtype="i4") if self.policy!="wait" else None,None]
        return elapsed,spec,[None]*(len(elapsed)-3)+[cold,raw,None]


def trial(ep,rate,seed,seconds):
    b=ep.b
    stamps,rows=arrivals(b,rate,seed,1024//b,seconds)
    C=1 if ep.policy=="monolithic" else 480//ep.chunk
    times=np.empty((len(rows),C+2))
    masks=[];demand=[];patterns={};trace_rows=[]
    _,_,_,longlists,rawlists,_=workload.canonical(b)
    for j,r in enumerate(rows):
        times[j],spec,need=ep.run(r)
        assert np.array_equal(need[-3],longlists[r]) and np.array_equal(need[-2],rawlists[r])
        # Tied scores may give different early hints across repeated visits.
        # Hash real addresses after the timed request solely to deduplicate traces.
        signature=(int(r),tuple(None if p is None else hashlib.sha256(p).digest() for p in spec))
        if signature not in patterns:
            patterns[signature]=len(masks)
            masks.append(spec);demand.append(need)
        trace_rows.append(patterns[signature])
    template=np.zeros((len(masks),C+2))
    d=media.prepare(template,masks,demand)
    budget=int(max(d.page_union_per_row))
    assert budget*4096 <= ep.base.stage.nbytes
    spec_on=ep.policy not in ("monolithic","wait")
    m=media.run(d,stamps,np.array(trace_rows),1,prefetch=spec_on,page_budget=budget,
                callback=lambda slot,group,row,stage:times[group,stage])
    ep.base.memory()
    m={k:v for k,v in m.items() if np.isscalar(v)}
    measured=m["measured_queries"]
    for t in ("cold","raw"):
        for c in ("spec_issued","spec_waste","need_cached","need_inflight","need_miss","queued_cancelled","demand_issued"):
            m[f"{t}_{c}_per_q"]=m[f"{t}_{c}"]/measured
    m["spec_pages_per_q"]=sum(m[t+"_spec_issued_per_q"] for t in ("cold","raw"))
    m["wasted_pages_per_q"]=sum(m[t+"_spec_waste_per_q"] for t in ("cold","raw"))
    m["useful_pages_per_q"]=sum(m[f"{t}_need_{c}_per_q"] for t in ("cold","raw") for c in ("cached","inflight","miss"))
    m["waste_pct_of_issued_prefetch"]=100*m["wasted_pages_per_q"]/max(1e-12,m["spec_pages_per_q"])
    m["waste_pct_of_all_reads"]=100*m["wasted_pages_per_q"]/(m["useful_pages_per_q"]+m["wasted_pages_per_q"])
    return dict(m,seed=seed,offered_qps=rate,b=b,chunk=ep.chunk,policy=ep.policy,
                recall=.965625,gpu_sw_ms=times.sum(1).mean(),stage_ms=times.mean(0).tolist(),
                peak_gib=ep.base.peak/(1<<30),physical_page_budget=budget,seconds=seconds)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--seconds",type=float,default=8.)
    p.add_argument("cases",nargs="+",help="chunk,policy,rate or chunk,policy,@ for the stage-replay winner")
    opt=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    mon=Monitor()
    try:
        mon.wait_idle()
        ep=Endpoint()
        for case in opt.cases:
            c,policy,r=case.split(",")
            chunk=int(c)
            if r=="@":
                import csv
                f=Path(f"build/stream30/results/b{opt.batch}.chunk{chunk}.{policy}.point.csv")
                with f.open() as src:row=next(csv.DictReader(src))
                center=int(row["offered_qps"])
                rates=[center,5*round(.9*center/5),5*round(.8*center/5),5*round(.7*center/5)]
            else:
                rates=[int(r)]
            ep.configure(opt.batch,chunk,policy)
            for rate in rates:
                pair=[]
                for seed in (12933,84519):
                    path=OUT/f"b{opt.batch}.c{chunk}.{policy}.r{rate}.s{seed}.{opt.seconds:g}s.json"
                    if path.exists():
                        pair.append(json.loads(path.read_text()))
                        continue
                    while True:
                        mon.wait_idle()
                        mark=len(mon.samples)
                        out=trial(ep,rate,seed,opt.seconds)
                        if not any(other for _,other in mon.samples[mark:]):break
                        print("retrying shared-device window",flush=True)
                    out["gpu_checks"]=len(mon.samples)-mark
                    path.write_text(json.dumps(out,default=lambda v:v.item(),indent=2))
                    pair.append(out)
                    print(path.name,round(out["completed_qps"],2),round(out["mean_ms"],3),out["passed"],flush=True)
                if all(x["passed"] for x in pair):
                    break
    finally:
        mon.finish()


if __name__=="__main__":
    main()
