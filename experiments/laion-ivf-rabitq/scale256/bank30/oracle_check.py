"""Independent exhaustive, real-address and timing checks for the equal-budget oracle."""
import argparse
from functools import lru_cache
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from oracle import BANKS, CHANNELS, SENSE, TRANSFER, OUTPUT, assign_slots, pad_to_budget, residual, select_pages

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"stream30"))
import media

ARCHIVE=Path("build/delta30/epilogue")
STRICT=Path("build/laion-ivf/strict256")


def examples():
    rng=np.random.default_rng(382)
    for _ in range(150):
        n=rng.integers(3,12)
        pages=media.COLD + np.arange(n)*BANKS + rng.choice([0,16,32,1,17,2],n)
        allowed=pages[rng.random(n)<.7]
        cap=rng.integers(0,len(allowed)+1)
        picks=select_pages(pages,cap,allowed)
        optimum=min(residual(np.setdiff1d(pages,p)) for p in itertools.combinations(allowed,cap))
        assert residual(np.setdiff1d(pages,picks))==optimum
    # Include a deliberately unbalanced channel whose transfers span sense intervals.
    sets=[media.COLD+np.arange(1200)*16,media.COLD+np.arange(2000)*16,
          media.COLD+np.arange(3000), media.COLD+np.arange(40)*BANKS]
    for pages in sets:
        p=select_pages(pages,17)
        vectors=[[pages],[np.setdiff1d(pages,p)]]
        d=media.prepare(np.zeros((2,1)),[[None],[None]],vectors)
        observed=media.isolate(d,False)["service_ms"]*media.TICKS_MS
        expected=[residual(x[0])[1] for x in vectors]
        np.testing.assert_allclose(observed,expected,rtol=0,atol=1e-6)
    return dict(exhaustive_lexicographic_optima=150,physical_transfer_crosschecks=8)


def caps(n,counts,budget):
    if budget>=n:
        return 0
    return next(k for k in range(1,int(counts.max())+1) if np.maximum(counts-k,0).sum()<=budget)


def latest_return_bound(pages, times):
    """Conservative completion bound if all physical reads arrived only at the last hint.

    All oracle waves in this study fit global QD. Each card finishes its last sense
    after at most D senses, then the busiest channel needs at most M transfers.
    """
    if not len(pages):
        return 0
    depth=np.unique(pages%BANKS,return_counts=True)[1].max()
    channel_load=np.bincount(pages%CHANNELS).max()
    return int(times[-1])*3+int(depth)*SENSE+int(channel_load)*TRANSFER


def check_trace(path,required):
    result=[]
    @lru_cache(None)
    def oracle(row,budget):
        need=required[row]
        picks=select_pages(need,budget)
        assert np.isin(picks,need).all() and len(np.unique(picks))==len(picks)==min(len(need),budget)
        depth,ticks=residual(np.setdiff1d(need,picks,assume_unique=True))
        counts=np.unique(need%BANKS,return_counts=True)[1]
        assert depth==caps(len(need),counts,budget)
        return picks,depth,ticks
    with np.load(path) as f:
        rows=f["rows"]; cap=f["delta_cold_spec_issued"]
        ptr=f["delta_hint_offsets"]; ft=f["delta_hint_since_start_ns"]; fp=f["delta_hint_page_ids"]
        np.testing.assert_array_equal(cap,np.diff(ptr))
        gate=f["delta_scan_and_plan_ms"]
        cold_stall=f["delta_cold_stall_ms"]
        cut=len(rows)//5
        for j in range(cut,len(rows)):
            row=int(rows[j]); need=required[row]; budget=int(cap[j])
            stamp=ft[ptr[j]:ptr[j+1]]; previous=fp[ptr[j]:ptr[j+1]]
            picks,depth,ticks=oracle(row,budget)
            exact=pad_to_budget(picks,need,previous)
            assert len(exact)==budget
            assert len(np.setdiff1d(exact,need))==max(0,budget-len(need))
            relaxed=np.intersect1d(need,previous,assume_unique=True)
            strict_res=residual(np.setdiff1d(need,relaxed,assume_unique=True))[1]
            # Relaxed old-ring oracle knows the final necessary IDs but can only
            # choose among original actual publications. All were in cache on reveal.
            np.testing.assert_allclose(strict_res/media.TICKS_MS,cold_stall[j],rtol=0,atol=1e-6)
            pair,pair_t=assign_slots(picks,stamp)
            exact,exact_t=assign_slots(exact,stamp)
            gate_tick=round(gate[j]*media.TICKS_MS)
            cap_slack=gate_tick-latest_return_bound(pair,pair_t)
            exact_slack=gate_tick-latest_return_bound(exact,exact_t)
            result.append((budget,len(need),len(picks),len(relaxed),strict_res,depth,ticks,
                           cap_slack,exact_slack,budget-len(picks)))
    return np.asarray(result,dtype="i8")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rate",type=int,default=760)
    opt=p.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    short=np.load(STRICT/"30m.p480.k512.short.npy")[256:].reshape(256,4,512)
    required=[np.unique(g[g>=6_500_000]//8)+media.COLD for g in short]
    sources=[ARCHIVE/f"pair.b4.r{opt.rate}.s{seed}.8s.npz" for seed in (12933,84519)]
    arr=np.concatenate([check_trace(path,required) for path in sources])
    summary=dict(**examples(),sources=[x.name for x in sources],groups=len(arr),
                 cap_mean=arr[:,0].mean(),cap_min=int(arr[:,0].min()),cap_max=int(arr[:,0].max()),
                 over_budget_vs_demand_groups=int(np.sum(arr[:,-1]>0)),
                 previous_published_useful_pages_per_q=arr[:,3].mean()/4,
                 known_published_set_oracle_stall_us=arr[:,4].mean()/3000,
                 unrestricted_oracle_stall_us=arr[:,6].mean()/3000,
                 unrestricted_issued_per_q=arr[:,2].mean()/4,
                 strictly_equalized_waste_per_q=arr[:,-1].mean()/4,
                 unrestricted_depth_hist={str(int(x)):int(y) for x,y in zip(*np.unique(arr[:,5],return_counts=True))},
                 minimum_guaranteed_before_cold_gate_us_cap=arr[:,7].min()/3000,
                 minimum_guaranteed_before_cold_gate_us_strict=arr[:,8].min()/3000,
                 cap_all_reads_certifiably_ready=bool(np.all(arr[:,7]>=0)),
                 strict_all_reads_certifiably_ready=bool(np.all(arr[:,8]>=0)))
    text=json.dumps(summary,indent=2)+"\n"
    (OUTPUT/f"r{opt.rate}.validated.json").write_text(text)
    print(text,end="")


if __name__=="__main__":
    main()
