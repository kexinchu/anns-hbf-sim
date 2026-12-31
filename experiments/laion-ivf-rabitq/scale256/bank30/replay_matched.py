"""Insert measured bank-policy costs and publications into the common 30M service traces."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
from replay import OUT, SOURCE, SEEDS, oracle_records, publish, read_capture


class Capture:
    def __init__(self,path,anchor):
        with np.load(path) as data:
            self.trace=dict(data)
        self.modes=list(self.trace["mode_names"])
        with np.load(anchor) as a:
            self.setup=np.rint(np.median(a["setup_before_search_ns"],axis=0)).astype("i8")
            self.plan=np.rint(np.median(a["cold_plan_after_search_ns"],axis=0)).astype("i8")

    @lru_cache(None)
    def events(self, arm, row):
        a,b=self.trace[arm+"_page_offsets"][row:row+2]
        pg,ts,g=(self.trace[arm+"_"+k][a:b] for k in ("page_ids","release_ns","group"))
        order=np.argsort(ts,kind="stable")
        assert np.all(ts>=0) and len(pg)==len(np.unique(pg))
        return pg[order],ts[order],g[order]

    def gpu_ns(self, row, mode):
        return int(self.trace["gpu_ns"][row,self.modes.index(mode)])

    @lru_cache(None)
    def policy(self, row, mode, design):
        legacy=self.gpu_ns(row,"legacy")
        if design in ("standalone","standalone_full"):
            p,t,_=self.events("legacy" if mode=="incremental" else "standalone_"+mode,row)
            if design=="standalone":
                cap=min(len(self.events(label,row)[0]) for label in ("legacy","standalone_score","standalone_bank"))
                p,t=p[:cap],t[:cap]
            g=legacy if mode=="incremental" else self.gpu_ns(row,mode)
        elif mode=="incremental":
            p,t,_=self.events("delta",row)
            # The credit addresses were recorded alongside the matched wider pool.
            # Move these scan-progress markers onto the original single-publisher clock.
            t=np.rint(t*legacy/self.gpu_ns(row,"trace")).astype("i8")
            g=legacy
        else:
            p,t,groups=self.events(mode,row)
            if design=="shared_workers":
                g=self.gpu_ns(row,"trace")
            elif design=="paired":
                g=self.gpu_ns(row,mode)
                # Choice is from the identical matched pool and equal per-prefix credits.
                # Schedule each commit at the stand-alone worker's actual commit for
                # that producer group, after all dependencies in the matched prefix.
                _,single,sgroups=self.events("standalone_"+mode,row)
                commit={i:int(single[sgroups==i].max()) for i in np.unique(sgroups)}
                complete=int(self.trace["worker_done_ns"][row,self.modes.index(mode)])
                t=np.maximum.accumulate([commit.get(int(i),complete) for i in groups]).astype("i8")
            else:raise ValueError(design)
        return p,t,g

    def transform(self, archived, rows, arm, design):
        out=[]
        for j,row in enumerate(rows):
            row=int(row)
            phase=archived[j][0].copy()
            pages,t,g=self.policy(row,arm,design)
            pre=int(phase[0]);setup=int(self.setup[row]);tail=int(self.plan[row])
            legacy=self.gpu_ns(row,"legacy")
            # Preserve the actual per-request service variation from the original
            # 30M end-to-end run. Only substitute the measured per-row scan difference.
            delta=g-legacy
            span=pre-setup-tail+delta
            if span<=0:
                raise ValueError(f"Invalid mapped scan interval row={row}, pre={pre}, delta={delta}")
            # Affine scan-progress alignment for events inside the call. After GPU
            # completion, the real worker lag stays in wall-clock nanoseconds.
            mapped=setup+np.rint(np.minimum(t,g)*(span/g)).astype("i8")+np.maximum(t-g,0)
            phase[0]=max(pre+delta,int(mapped[-1]) if len(mapped) else 0)
            out.append((phase,pages,mapped,0))
        return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trace",type=Path,default=Path("build/bank30/kernel/trace.npz"))
    p.add_argument("--anchor",type=Path,default=OUT/"phase_anchor.npz")
    p.add_argument("--design",choices=["paired","standalone","standalone_full","shared_workers"],default="paired")
    p.add_argument("--rates",nargs="+",type=int,default=[750,760,775,800,650,770])
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--arms",nargs="+",default=["incremental","bank","score","oracle_exact","oracle_cap"])
    p.add_argument("--out",type=Path)
    o=p.parse_args()
    dst=o.out or OUT/o.design
    cap=Capture(o.trace,o.anchor)
    for rate in o.rates:
        for seed in o.seeds:
            src=SOURCE/f"pair.b4.r{rate}.s{seed}.8s.npz"
            rows,a,archive,_=read_capture(src)
            ref=cap.transform(archive,rows,"incremental",o.design)
            for arm in o.arms:
                if (dst/f"r{rate}.s{seed}.{arm}.json").exists():continue
                if arm=="incremental":records=ref
                elif arm in ("oracle_cap","oracle_exact"):records=oracle_records(ref,rows,arm=="oracle_exact")
                else:records=cap.transform(archive,rows,arm,o.design)
                limits=records if o.design=="standalone_full" and arm in ("bank","score") else ref
                publish(dst,arm,rate,seed,rows,a,limits,records)
                # The primary strictly matches every row's cumulative and per-wave physical credits.
                if arm in ("bank","score") and o.design in ("paired","shared_workers"):
                    for row in np.unique(rows):
                        np.testing.assert_array_equal(np.bincount(cap.events("delta",int(row))[2],minlength=4),
                                                      np.bincount(cap.events(arm,int(row))[2],minlength=4))


if __name__=="__main__":main()
