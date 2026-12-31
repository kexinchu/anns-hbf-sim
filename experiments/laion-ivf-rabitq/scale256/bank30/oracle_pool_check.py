"""Distinguish availability, constrained optimal bank depth, and real page completion."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from oracle import OUTPUT, SENSE, TRANSFER, residual, select_pages
from oracle_check import STRICT, media
from oracle_visible import select_visible_stages, saturate_stages


def small_cases():
    rng=np.random.default_rng(9943)
    for _ in range(160):
        count=int(rng.integers(2,11))
        n=np.arange(count)*20000+rng.choice([1,17,1,2],count)
        t=rng.integers(0,5,count); b=rng.integers(0,4,4)
        vis=[n[t==w] for w in range(4)]
        plan,depth,_=select_visible_stages(n,vis,b)
        ss=np.concatenate(plan)
        assert residual(np.setdiff1d(n,ss))[0]==depth
        available=np.flatnonzero(t<4)
        minimum=count
        allowed_suffix=np.cumsum(b[::-1])[::-1]
        for mask in range(1<<len(available)):
            picked=available[((mask>>np.arange(len(available)))&1).astype(bool)]
            required_suffix=np.array([(t[picked]>=j).sum() for j in range(4)])
            if (required_suffix<=allowed_suffix).all():
                bank_counts=np.unique(np.delete(n,picked)%20_000,return_counts=True)[1]
                minimum=min(minimum,bank_counts.max(initial=0))
        assert depth==minimum
    return 160


def inspect(path):
    raw=np.load(STRICT/"30m.p480.k512.short.npy")[256:].reshape(256,4,512)
    fields=("budget","cold_required","mapped_visible_pages","visible_required_pages","cap_issued","equal_issued",
            "equal_waste","bank_ideal","score_ideal","old_ideal","restricted_depth",
            "union_lower_tick","constrained_lower_tick","cap_ideal_tick","exact_ideal_tick","unrestricted_tick")
    stats=[]
    spec={"capped":[],"equal":[]}
    demand=[]; gpu=[]
    with np.load(path) as f:
        data={k:f[k] for k in f if any(k.startswith(s) for s in ("pool_","delta_","bank_","score_"))
              and not k.endswith("short_ids") and not k.endswith("short_scores") and not k.endswith("_score")}
        times=f["stage_reveal_ns"]; gt=f["gpu_ns"][:,3]
        if "selector_stage_group" in f:
            order=np.argsort(times,axis=1,kind="stable")
            for actual in f["selector_stage_group"].transpose(1,0,2):
                np.testing.assert_array_equal(order,actual)
    for row,(stages,scan_end) in enumerate(zip(times,gt,strict=True)):
        need=media.COLD+np.unique(raw[row][raw[row]>=6_500_000]//8)
        def events(arm):
            a,b=data[arm+"_page_offsets"][row:row+2]
            return data[arm+"_page_ids"][a:b].astype("i4"),data[arm+"_group"][a:b]
        released=np.argsort(stages,kind="stable")
        pids,pg=events("pool")
        old,og=events("delta")
        vis=[np.union1d(pids[pg==g],old[og==g]) for g in released]
        budget=[np.count_nonzero(og==g) for g in released]
        all_visible=np.unique(np.concatenate(vis))
        plan,h,detail=select_visible_stages(need,vis,budget)
        equal=saturate_stages(need,vis,budget,plan)
        flat=np.concatenate(plan); flat_equal=np.concatenate(equal)
        cap_ideal=residual(np.setdiff1d(need,flat))
        equal_ideal=residual(np.setdiff1d(need,flat_equal))
        assert h==cap_ideal[0]==equal_ideal[0]
        accumulated=set()
        for w,c,s,e in zip(vis,budget,plan,equal,strict=True):
            accumulated.update(w)
            assert set(s)<=accumulated and set(e)<=accumulated
            assert len(s)<=c==len(e)
        assert len(set(flat))==len(flat) and len(set(flat_equal))==sum(budget)
        # Include the release instants from actual GPU execution. If calibration
        # upper-bounds a timestamp by a few us past host CUDA completion, allowing
        # demand no earlier than that last release relaxes the visible-time oracle.
        ordered=stages[released]
        gate=max(int(scan_end),int(ordered[-1]))
        gpu.append(np.diff(np.r_[0,ordered,gate])/1e6)
        spec["capped"].append(plan+[None]);spec["equal"].append(equal+[None])
        demand.append([None]*len(vis)+[need])
        picks=select_pages(need,sum(budget),all_visible)
        global_picks=select_pages(need,sum(budget))
        pool_lo=residual(np.setdiff1d(need,picks))[1]
        depth_lb=h*SENSE+(TRANSFER if h else 0)
        lo=max(depth_lb,pool_lo)
        assert lo<=cap_ideal[1] and lo<=equal_ideal[1]
        ideal=lambda pages:residual(np.setdiff1d(need,pages))[1]
        stats.append((sum(budget),len(need),len(all_visible),detail["visible_useful"],len(flat),len(flat_equal),
                      len(np.setdiff1d(flat_equal,need)),ideal(events("bank")[0]),ideal(events("score")[0]),
                      ideal(old),h,pool_lo,lo,cap_ideal[1],equal_ideal[1],ideal(global_picks)))
    values=np.asarray(stats,dtype="i8"); m=len(values)
    results={k:values[:,j] for j,k in enumerate(fields)}
    results["clock_clamped_ns"]=np.maximum(0,times.max(axis=1)-gt)
    for name,hints in spec.items():
        d=media.prepare(gpu,hints,demand,incremental=True)
        # Wide inter-group spacing measures each physical gate including all of
        # that group's speculative transfers. There is no cross-job queueing here.
        ts=(np.arange(m)*1000).reshape(-1,1)
        out=media.run(d,ts,np.arange(m),1,per_group=True,trim=0)
        g=out["groups"]
        results[name+"_physical_ticks"]=np.rint(g["cold_stall_ms"]*media.TICKS_MS).astype("i8")
        for key in ("cold_spec_waste","cold_spec_issued","cold_need_inflight","cold_need_cached"):
            results[name+"_"+key]=g[key]
    return results


def report(rows,path,weights=None):
    if weights is None:
        weights=np.ones(len(rows["budget"]))
    total=int(weights.sum())
    mean=lambda name: float(np.average(rows[name],weights=weights))
    names=("unrestricted_tick","union_lower_tick","constrained_lower_tick","cap_ideal_tick",
           "exact_ideal_tick","capped_physical_ticks","equal_physical_ticks","score_ideal","bank_ideal","old_ideal")
    return dict(input=path.name,batches=total,expected_quantum_ns=1/3,
                mean_us={k:mean(k)/3000 for k in names},
                mean_pages_per_query={k:mean(k)/4 for k in ("cold_required","budget","mapped_visible_pages",
                    "visible_required_pages","cap_issued","equal_issued","equal_waste","capped_cold_need_inflight",
                    "equal_cold_need_inflight","equal_cold_need_cached")},
                depth_hist={str(int(h)):int(weights[rows["restricted_depth"]==h].sum())
                            for h in np.unique(rows["restricted_depth"])},
                groups_with_clock_clamp=int(weights[rows["clock_clamped_ns"]>0].sum()),
                max_clock_clamp_us=float(rows["clock_clamped_ns"].max()/1000),
                equal_arm_groups_physical_at_ideal=int(weights[rows["equal_physical_ticks"]==rows["exact_ideal_tick"]].sum()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("trace",type=Path,nargs="?",default=Path("build/bank30/kernel/trace.npz"))
    opt=parser.parse_args()
    rows=inspect(opt.trace)
    result=report(rows,opt.trace)
    result["input_sha256"]=hashlib.sha256(opt.trace.read_bytes()).hexdigest()
    result["exhaustive_causal_depth_instances"]=small_cases()
    if len(rows["budget"])==256:
        for rate in (750,760):
            weights=np.zeros(256,dtype="i8")
            for seed in (12933,84519):
                with np.load(f"build/delta30/epilogue/pair.b4.r{rate}.s{seed}.8s.npz") as f:
                    ids=f["rows"]; weights+=np.bincount(ids[len(ids)//5:],minlength=256)
            result[f"row_weighted_at_{rate}"]=report(rows,opt.trace,weights)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    dest=OUTPUT/(opt.trace.stem+".visible")
    np.savez_compressed(str(dest)+".npz",**rows)
    text=json.dumps(result,indent=2)+"\n"
    Path(str(dest)+".json").write_text(text)
    print(text,end="")
