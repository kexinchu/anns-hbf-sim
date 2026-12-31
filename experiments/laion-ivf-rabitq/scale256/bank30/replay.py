"""Same-arrival W=1 page-policy replay from real 30M GPU requests and mapped release times."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"delta30"))
import online
import media
import workload

SOURCE = Path("build/delta30/epilogue")
OUT = Path("build/bank30/results")
SEEDS = (12933, 84519)
PHASES = ("scan_and_plan_ms", "refine_and_plan_ms", "exact_ms")


def save_npz(path, arrays):
    out = path.with_suffix(".tmp")
    with out.open("wb") as f:
        np.savez_compressed(f, **arrays)
    out.replace(path)


@lru_cache(None)
def demand():
    _,_,_,cold,raw,_ = workload.canonical(4)
    return SimpleNamespace(cold=cold, raw=raw)


def read_capture(path):
    with np.load(path) as src:
        rows, arrival = src["rows"], src["arrival_ms"]
        phases = np.rint(np.array([src["delta_"+p] for p in PHASES]).T*1.e6).astype("i8")
        offsets, pages, times = [src["delta_"+p] for p in ("hint_offsets","hint_page_ids","hint_since_start_ns")]
        records = [(phases[j],pages[a:b],times[a:b],0) for j,(a,b) in enumerate(zip(offsets,offsets[1:]))]
        archived = {k[6:]:src[k] for k in src if k.startswith("delta_") and not k.startswith("delta_hint_")}
    assert np.array_equal(np.diff(offsets),[len(r[1]) for r in records])
    return rows, arrival, records, archived


def oracle_records(ref, rows, fill):
    from oracle import select_pages, assign_slots, pad_to_budget
    required = demand().cold
    # Rows and budgets repeat; the oracle's zero-cost, clairvoyant choice only depends on these keys.
    @lru_cache(None)
    def choose(row, cap):
        return select_pages(required[row],cap)
    out = []
    for (phase, previous, stamp, _), row in zip(ref, rows, strict=True):
        p=choose(int(row),len(previous))
        if fill and len(p)<len(previous):
            p=pad_to_budget(p,required[row],previous)
        p,s=assign_slots(p,stamp)
        assert len(p)==(len(previous) if fill else min(len(required[row]),len(previous)))
        out.append((phase,p,s,0))
    return out


def physical(records, rows, arrival):
    ctrl=online.pack(records, rows, demand())
    cap=int(max(ctrl.page_union_per_row))
    assert cap*4096<=128*2**20
    m=media.run(ctrl,arrival,np.arange(len(rows),dtype="i4"),1,prefetch=True,fast=False,
                per_group=True,page_budget=cap)
    t=m.pop("groups")
    done,drain=m.pop("done_ms"),m.pop("drain_ms")
    start=np.maximum(arrival[:,-1], np.r_[0,done[:-1]])
    service=done-start
    phases=np.stack([x[0] for x in records])/1e6
    np.testing.assert_allclose(service,phases.sum(1)+t["cold_stall_ms"]+t["raw_stall_ms"],rtol=0,atol=1e-5)
    np.testing.assert_array_equal(done,drain)
    assert m["raw_spec_issued"]==m["cold_queued_cancelled"]==0
    assert np.array_equal(t["cold_spec_issued"],t["cold_need_cached"]+t["cold_need_inflight"]+t["cold_spec_waste"])
    t.update({k:phases[:,i] for i,k in enumerate(PHASES)})
    first=np.array([r[2][0] if len(r[2]) else 0 for r in records])
    last=np.array([r[2][-1] if len(r[2]) else 0 for r in records])
    t.update(service_ms=service,done_ms=done,drain_ms=drain,first_hint_ns=first,last_hint_ns=last,
             physical_reads=t["cold_spec_issued"]+t["cold_demand_issued"]+t["raw_demand_issued"])
    m.update(no_tail=True,max_page_slots=cap,whole_window_mean_passed=m["mean_ms"]<=10)
    return m,t


def publish(outdir, arm, rate, seed, rows, arrival, ref, records, archived=None):
    outdir.mkdir(parents=True,exist_ok=True)
    key=outdir/f"r{rate}.s{seed}.{arm}"
    met, data=physical(records, rows, arrival)
    data.update(rows=rows,arrival_ms=arrival,cap=np.array([len(r[1]) for r in ref],dtype='i4'))
    used=np.array([len(r[1]) for r in records],dtype='i4')
    np.testing.assert_array_equal(data["cold_spec_issued"],used)
    assert np.all(used<=data["cap"])
    if arm in ("incremental","oracle_exact","bank","score"):
        assert np.array_equal(used,data["cap"])
    if archived is not None:
        for k in ("done_ms","drain_ms","cold_spec_issued","cold_spec_waste","raw_stall_ms","cold_stall_ms"):
            np.testing.assert_allclose(data[k],archived[k],atol=1e-5,rtol=0)
    cut=len(rows)//5
    met.update(arm=arm,seed=seed,offered_qps=rate,trim_batches=cut,batch=4,slots=1,
               recall_at_10=.965625,avg_cap_per_batch=float(np.mean(data["cap"][cut:])),
               unspent_pages=int((data["cap"][cut:]-used[cut:]).sum()),
               fraction_at_cap=float(np.mean(used[cut:]==data["cap"][cut:])))
    for k in ("cold_stall_ms","raw_stall_ms",*PHASES,"service_ms","cold_spec_issued","cold_spec_waste",
              "cold_need_cached","cold_need_inflight","cold_need_miss","raw_demand_issued","physical_reads"):
        met[k+"_per_batch"]=float(np.mean(data[k][cut:]))
    save_npz(Path(str(key)+".npz"),data)
    Path(str(key)+".json").write_text(json.dumps(met,default=lambda v:v.item(),indent=2)+"\n")
    print(key.name,round(met["completed_qps"],2),round(met["mean_ms"],4),round(met["cold_stall_ms_per_batch"]*1000,2),
          round(met["cold_spec_waste_per_batch"]/4,2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rates",nargs="+",type=int,default=[760,750,775,800,650,770])
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--arms",nargs="+",default=["incremental","oracle_cap","oracle_exact"])
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--source",type=Path,default=SOURCE)
    opt=p.parse_args()
    for rate in opt.rates:
        for seed in opt.seeds:
            path=opt.source/f"pair.b4.r{rate}.s{seed}.8s.npz"
            rows,arrival,ref,archived=read_capture(path)
            for arm in opt.arms:
                if (opt.out/f"r{rate}.s{seed}.{arm}.json").exists():continue
                if arm=="incremental":
                    records=ref
                elif arm.startswith("oracle_"):
                    records=oracle_records(ref,rows,arm=="oracle_exact")
                else:raise ValueError(arm)
                publish(opt.out,arm,rate,seed,rows,arrival,ref,records,archived if arm=="incremental" else None)


if __name__=="__main__":main()
