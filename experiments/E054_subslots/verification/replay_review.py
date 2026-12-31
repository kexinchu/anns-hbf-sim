"""T197. Reconstruct all EventLab/Calendar E054 run metrics from immutable group clocks."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache
import sys
from reference import E, P, ROOT, E39, E46, STORE, N, USE, TPS, SLOTS, BASE, BASE_QPS, BASE_BW, load, source, sha, ints, layout, keys_and_pages, pinned
from events import ack_checks, bells_checked, clock, summary
from ceiling import floor_ticks, rates

BIG=ROOT/"build/e054-subslots"
RUNS=E/"results"


@lru_cache(maxsize=None)
def digest(path):
    return sha(path)


def backend(build):
    raw=RUNS/build/"raw"
    meta=load(source(raw/"build.json"))
    assert meta["cmd"][-2:]==["-o",str(raw/"replay")]
    for fn,h in meta["hashes"].items():
        assert digest(fn)==h,fn
    frozen=source(E46/"wire64-001/raw/clock.cpp").read_text()
    shared=frozen[:frozen.index("struct Group {")]
    pos=shared.index("    void check(U count")
    counters="    std::array<U,4> counters() const {return {any_ps,rx*delivered,senses,cache_hits};}\n"
    shared=shared[:pos]+counters+shared[pos:]
    headers=E.parent/"E047_h200-comparison/results/build-001/raw/source/experiments/E047_h200-comparison/code"
    members=[source(headers/name).read_text() for name in ("calendar.hpp","detail.hpp")]
    members+=[source(raw/"source/experiments/E054_subslots/code/driver.hpp").read_text()]
    assert source(raw/"driver.cpp").read_text()=="#include <queue>\n"+shared+"\n".join(members)
    print("PASS read-only clocks frozen from E046 and E047,",len(meta["hashes"]),"build artifact hashes")


def case_review(case,counts,audit):
    config=load(case/"config.json")
    k,lead=config["slots"],config["lead"]
    name=case.name
    gate=config.get("gate",0)
    assert config["name"]==name and k in SLOTS and 0<lead<=k
    assert config["backend"] in ("calendar","detailed")
    run=case.parent.parent.name
    spec=layout(counts,k,full=name=="fp32")
    signed=load(source(RUNS/"gpu-001/raw/checks.json"))["sq"]
    rate=ints(case/"fees.csv")
    assert len(rate)==2*len(spec)
    fp=name=="fp32"
    if k==2 and not gate:
        ref=P/"results/base-002/raw/fp32" if fp else BASE
        assert rate==ints(source(ref/"fees.csv"))
    else:
        from price_review import verify
        verify(case,config,spec,rate)
    summed=Counter()
    response=[]
    passes=[]
    floors=0
    for r in range(2):
        fees=[v for v in rate if v["rep"]==r]
        here=case/f"r{r}"
        external=BIG/run/name/f"r{r}"
        stats=load(here/"stats.json")
        g=ints(here/"groups.csv")
        rec=load(here/"receipt.json")
        cmdsrc=STORE/f"list_fp32/commands{r}.bin" if fp else BIG/f"gpu-001/k{k}/commands{r}.bin"
        exe=Path(rec["command"][0])
        build=exe.parent.parent.name
        assert exe==RUNS/build/"raw/replay"
        assert build in ("build-001","build-002") and (not gate or build!="build-001")
        assert rec["command"]==[str(exe),config["backend"],str(k),str(lead),str(r),str(cmdsrc),str(case/"fees.csv"),str(external)]+([str(gate)] if build!="build-001" else [])
        assert rec["returncode"]==0 and rec["started"]<=rec["finished"] and not rec["stderr"]
        assert set(rec["inputs"])=={str(exe),str(case/"fees.csv"),str(cmdsrc)}
        assert set(rec["outputs"])=={str(external/q) for q in ("stats.json","groups.csv","ack.u32","bells.csv")}
        for path,h in {**rec["inputs"],**rec["outputs"]}.items():
            assert digest(path)==h,path
        if not fp: assert digest(str(cmdsrc))==signed[str(cmdsrc)]
        for fn in ("stats.json","groups.csv"):
            assert digest(str(external/fn))==digest(str(here/fn))
        assert stats["drained"] and (stats["rep"],stats["tr_us"])==(r,2)
        assert stats["senses"]+stats["cache_hits"]==stats["cq_retired"]==stats["delivered"]==stats["pages"]==N
        assert stats["cache_hits"]==0
        if k==2 and not gate:
            old=ref/f"r{r}"
            old_stats=load(source(old/"stats.json"))
            assert stats=={key:old_stats[key] for key in stats}
            old_groups=ints(source(old/"groups.csv"))
            assert old_groups==[{key:v[key] for key in old_groups[0]} for v in g]
            old_out={Path(f).name:h for f,h in load(source(old/"receipt.json"))["outputs"].items()}
            for q in ("ack.u32","bells.csv"):
                assert old_out[q]==digest(str(external/q))
        ack_checks(external/"ack.u32",g)
        bells_checked(external/"bells.csv",g,fees,lead,stats,gate)
        bill,lat=clock(g,fees,spec,k,lead,stats,gate=gate)
        floors+=floor_ticks(fees,g)
        summed.update(bill)
        response.extend(lat)
        passes.append(summary(bill,lat))
        audit.update(groups=len(g),passes=1,bells=stats["bells"],pages=stats["pages"])
    d=summary(summed,response)
    d.update(rates(floors))
    assert d["mean_ms"]<=10 and d["useful_GBs"]<=d["optimistic_GBs"]
    if k==2 and not fp and not gate:
        assert abs(d["qps"]-BASE_QPS)<1e-6 and abs(d["useful_GBs"]-BASE_BW)<1e-6
    fields="qps useful_GBs wire_GBs any_pct channel_pct active_GBs mean_ms p99_ms wait_us contention_us optimistic_GBs"
    print(run,name,config["backend"],", ".join(f"{col}={d[col]:.5f}" for col in fields.split()))
    return d,passes,config


def collect(selected):
    counts=keys_and_pages()
    for q in sorted(RUNS.glob("build-*/run.json")):
        if load(q)["status"]=="completed":backend(q.parent.name)
    audit=Counter()
    catalog={}
    paired=defaultdict(list)
    for name in selected:
        run=RUNS/name
        receipt=pinned(run)
        if receipt["status"]!="completed":
            print("Excluded failed run",name)
            continue
        for cfg in sorted((run/"raw").glob("*/config.json")):
            assert receipt["environment"]["resource"]=="cpu"
            case=cfg.parent
            pooled,passes,settings=case_review(case,counts,audit)
            catalog[name,case.name]=(pooled,passes,settings)
            paired[case.name].append((name,settings["backend"]))
    for case,runs in paired.items():
        for run,mode in runs:
            if mode!="detailed" and not run.startswith("parity-"): continue
            ref=next((n for n,v in runs if v=="calendar" and not n.startswith("parity-")),None)
            if not ref and sys.argv[1:]:continue
            assert ref
            for rep in (0,1):
                for fn in ("ack.u32","bells.csv","groups.csv","stats.json"):
                    assert digest(str(BIG/run/case/f"r{rep}"/fn))==digest(str(BIG/ref/case/f"r{rep}"/fn))
            print("PASS independent baseline/backend byte comparison",case,ref,run)
    print("PASS",len(catalog),"replays",dict(audit))
    return catalog


if __name__=="__main__":
    assert __debug__
    collect(sys.argv[1:] or sorted(q.parent.name for q in RUNS.glob("*/run.json")))
