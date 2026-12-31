"""Perfect-readiness counterfactual using actual kernel hints and frozen demand rows."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream30"))
import media

OUT = Path("build/delta30/check")
STRICT = Path("build/laion-ivf/strict256")


def summarize(path):
    observed_waste=None
    observed_wait=None
    observed_raw=None
    with np.load(path) as f:
        if "hint_qid" in f:
            batch = (f["hint_qid"].astype("i8") - 256) // 4
            flat = f["hint_page"]
            rows = np.arange(256)
            hints = [flat[batch == j] for j in rows]
        else:
            rows = f["rows"]
            cut = int(.20 * len(rows))
            flat, spans = f["delta_hint_page_ids"], f["delta_hint_offsets"]
            hints = [flat[x:y] for x,y in zip(spans[cut:-1],spans[cut+1:])]
            rows = rows[cut:]
            issued = f["delta_cold_spec_issued"][cut:]
            np.testing.assert_array_equal(issued, np.diff(spans)[cut:])
            observed_waste=f["delta_cold_spec_waste"][cut:]
            observed_wait=f["delta_cold_stall_ms"][cut:]*1000
            observed_raw=f["native_raw_stall_ms"][cut:]*1000
            np.testing.assert_array_equal(observed_raw,f["delta_raw_stall_ms"][cut:]*1000)
    short = np.load(STRICT / "30m.p480.k512.short.npy")[256:].reshape(256, 4, 512)
    required = [np.unique(row[row >= 6_500_000] // 8) + media.COLD for row in short]
    before, after, counts = [], [], []
    def bank_depth(pages):
        return np.unique(pages % 20000, return_counts=True)[1].max(initial=0)
    for row,h in zip(rows,hints,strict=True):
        n = required[row]
        assert len(np.unique(h)) == len(h)
        miss = np.setdiff1d(n,h,assume_unique=True)
        useful = len(n) - len(miss)
        before.append([n])
        after.append([miss])
        counts.append((len(n),len(h),useful,len(h)-useful,bank_depth(n),bank_depth(miss)))
    counts=np.asarray(counts)
    if observed_waste is not None:
        np.testing.assert_array_equal(counts[:,3],observed_waste)
    def stalls(items):
        t = media.prepare(np.zeros((len(items),1)), [[None] for _ in items],items)
        return media.isolate(t,False)["service_ms"] * 1000
    demand_us, oracle_us=stalls(before),stalls(after)
    result=dict(source=path.name, groups=len(rows), batch=4,
                counterfactual="All useful hints complete at the cold gate; no waste contention; W=1.",
                need_pages_per_query=counts[:,0].mean()/4, hints_per_query=counts[:,1].mean()/4,
                useful_pages_per_query=counts[:,2].mean()/4, wasted_per_query=counts[:,3].mean()/4,
                wasted_fraction=counts[:,3].sum()/counts[:,1].sum(),
                needed_coverage=counts[:,2].sum()/counts[:,0].sum(),
                native_cold_us=demand_us.mean(), ideal_cached_hints_cold_us=oracle_us.mean(),
                ideal_saved_us=(demand_us-oracle_us).mean(),
                unchanged_max_senses_per_bank_microbatches=int((counts[:,4]==counts[:,5]).sum()),
                bank_depth_decrease_microbatches=int((counts[:,4]>counts[:,5]).sum()))
    transitions, frequencies=np.unique(counts[:,4:6],return_counts=True,axis=0)
    result["cold_max_bank_depth"]={f"{a}->{b}":int(n) for (a,b),n in zip(transitions,frequencies)}
    if observed_wait is not None:
        with np.load(STRICT/"30m.p480.k512.final.npz") as f:
            rids=f["ids"][256:].reshape(256,4,256)
        raw=[[np.unique(g//4)] for g in rids]
        raw_us=stalls(raw)[rows]
        np.testing.assert_allclose(raw_us,observed_raw,rtol=0,atol=.000334)
        raw_depth, freq=np.unique([bank_depth(raw[row][0]) for row in rows],return_counts=True)
        result.update(actual_cold_stall_us=observed_wait.mean(),
                      groups_within_one_tick_of_ideal=int((np.abs(observed_wait-oracle_us)<=.000334).sum()),
                      raw_max_bank_depth={f"{x}->{x}":int(n) for x,n in zip(raw_depth,freq)},
                      native_and_delta_raw_us=raw_us.mean(),raw_pages_per_query=np.mean([len(raw[row][0]) for row in rows])/4)
    return result


def combine(records):
    groups=sum(r["groups"] for r in records)
    result=dict(groups=groups, per_seed=records)
    for key in ("need_pages_per_query","hints_per_query","useful_pages_per_query","wasted_per_query",
                "native_cold_us","ideal_cached_hints_cold_us","ideal_saved_us","actual_cold_stall_us",
                "native_and_delta_raw_us","raw_pages_per_query"):
        result[key]=sum(r[key]*r["groups"] for r in records)/groups
    result["wasted_fraction"]=result["wasted_per_query"]/result["hints_per_query"]
    result["needed_coverage"]=result["useful_pages_per_query"]/result["need_pages_per_query"]
    for key in ("unchanged_max_senses_per_bank_microbatches","bank_depth_decrease_microbatches",
                "groups_within_one_tick_of_ideal"):
        result[key]=sum(r[key] for r in records)
    for key in ("raw_max_bank_depth","cold_max_bank_depth"):
        result[key]={transition:sum(r[key].get(transition,0) for r in records)
                     for transition in sorted(set().union(*(r[key] for r in records)))}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",type=Path,nargs="*",default=[Path("build/delta30/online/unforced.npz")])
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    records=[summarize(path) for path in args.paths]
    text=json.dumps(combine(records) if len(records)>1 else records[0],indent=2)+"\n"
    stem=args.paths[0].stem
    if len(records)>1:
        stem=stem.split(".s")[0]+".pooled"
    target=args.output or OUT/("prefetch_ceiling.json" if stem=="unforced" else stem+".ceiling.json")
    target.write_text(text)
    print(text,end="")
