"""Recalculate every numeric field in E056 analysis from per-pass traces."""
import csv, math, sys
from statistics import mean
from base56 import E, V, RUNS
from pathlib import Path
from base56 import ROOT, TPS, N, load, read, old_prices, QB, BW, sha
from audit56 import check_setup,per_pass,totals

AN=E/"analysis"


def compare(row,expected):
    assert set(row)==set(expected),(row.get("name"),set(row).symmetric_difference(expected))
    for key,want in expected.items():
        if isinstance(want,str):
            good=row[key]==want
        else:
            good=math.isclose(float(row[key]),want,rel_tol=1e-11,abs_tol=1e-8)
        assert good,(row.get("name"),row.get("rep"),key,row[key],want)


def record(case,cfg,observed,which):
    ix=(0,1) if which=="pooled" else [which]
    pairs=[observed[i] for i in ix]
    d,bill=totals(pairs)
    n=16*len(pairs)
    stats=[load(case/f"r{i}/stats.json") for i in ix]
    fields="qps useful_GBs wire_GBs mean_ms p99_ms any_pct channel_pct active_GBs cycle_us slow_pct".split()
    values={k:d[k] for k in fields}
    denom=3_000_000*n
    values.update(run=case.parent.parent.name,name=case.name,rep=which,mode=cfg["mode"],
                  fee_per_group_us=bill["fee"]/(3*denom),threshold_pct=cfg["watermark"],
                  interval_ns=mean(cfg["periods"][i] for i in ix)/3000,
                  reserved_ns=bill["reserved"]/bill["pages"]/3000,
                  peak_qd=max(v["peak_qd"] for v in stats),peak_slots=max(v["peak_slots"] for v in stats))
    denom=3_000_000*n
    start_front=sum(old_prices(i)[0]["front_ticks"] for i in ix)
    eligible=bill["route"]-start_front
    values.update(front_us=bill["route"]/denom,eligible_front_us=eligible/denom,base_us=bill["base"]/denom,
                  loss_us=bill["contention"]/denom,pre_us=(bill["pre"]-bill["fee"])/denom,post_us=bill["post"]/denom,
                  wait_us=bill["wait"]/denom,score_us=(bill["base"]+bill["contention"])/denom,fee_us=bill["fee"]/denom,
                  route_GBs=3000*bill["rx_front"]/eligible)
    for phase in ("front","pre","post","fee","score","wait"):
        values["rx_"+phase+"_us"]=bill["rx_"+phase]/denom
        values["late_"+phase+"_pages"]=bill["late_"+phase]/n
        values["issue_"+phase+"_pages"]=bill["issued_"+phase]/n
    values["rx_other_us"]=(bill["rx_pre"]+bill["rx_post"]+bill["rx_fee"])/denom
    assert abs(sum(values["rx_"+z+"_us"] for z in ("other","score","wait","front"))-N*4096/(16*3e6))<1e-7
    assert abs(sum(values[z+"_us"] for z in ("front","pre","post","wait","base","loss","fee"))-values["cycle_us"])<1e-7
    return values


def check(final):
    main=read(AN/"main.csv")
    byname={d["name"]:d for d in main}
    passes=read(AN/"passes.csv")
    perpass={(v["name"],int(v["rep"])):v for v in passes}
    assert len(byname)==len(main) and len(perpass)==len(passes)==2*len(main)
    endpoint={}
    for a in main:
        case=RUNS/a["run"]/"raw"/a["name"]
        cfg=load(case/"config.json")
        check_setup(case,cfg)
        assert cfg["backend"]=="calendar"
        sessions=[per_pass(case,cfg,r,full=False) for r in (0,1)]
        for r in (0,1):
            compare(perpass[a["name"],r],record(case,cfg,sessions,r))
        endpoint[a["name"]]=record(case,cfg,sessions,"pooled")
    base=endpoint["base"]
    null=endpoint["basex2"]
    assert abs(base["qps"]-QB)<1e-7 and abs(base["useful_GBs"]-BW)<1e-7
    for name,row in endpoint.items():
        row["vs_base_pct"]=100*(row["qps"]-QB)/QB
        row["vs_equal_fee_pct"]=100*(row["qps"]-null["qps"])/null["qps"] if row["fee_per_group_us"]==2 else ""
        row["saved_loss_us"]=base["loss_us"]-row["loss_us"]
        row["additional_wait_us"]=row["wait_us"]-base["wait_us"]
        row["net_saved_us"]=row["saved_loss_us"]-row["additional_wait_us"]-row["fee_us"]
        for z in ("front","score","wait","other"):
            row["delta_rx_"+z+"_us"]=row["rx_"+z+"_us"]-base["rx_"+z+"_us"]
        row["passes_threshold"]=int(row["mean_ms"]<=10 and row["qps"]>base["qps"] and row["useful_GBs"]>base["useful_GBs"] and row["loss_us"]<base["loss_us"])
        compare(byname[name],row)
    print("PASS",len(endpoint),"pooled rows",len(passes),"per-pass results and all fields")
    for name,v in sorted(endpoint.items(),key=lambda kv:-kv[1]["qps"]):
        print(f"{name} QPS {v['qps']:.5f}, waiting {v['wait_us']:.6f}, contention {v['loss_us']:.6f}, net saved {v['net_saved_us']:.6f} us, threshold {v['passes_threshold']}")
    # Cross-check all rounded numbers, then all matched control differences.
    named=set()
    for line in (AN/"all.md").read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| 配置"):continue
        name,*v=[x.strip().replace(",","") for x in line.strip("|").split("|")]
        assert name not in named
        named.add(name)
        cols="reserved_ns loss_us wait_us fee_us net_saved_us qps useful_GBs any_pct mean_ms p99_ms".split()
        for value,key in zip(v,cols,strict=True):
            w=endpoint[name][key]
            tol=.5*10**(-len(value.partition(".")[2]))+1e-8
            assert abs(float(value)-w)<=tol,(name,key,value,w)
    assert set(endpoint)==named
    refs=read(AN/"contrasts.csv")
    for row in refs:
        current=endpoint[row["case"]]
        control=endpoint[row["control"]]
        assert math.isclose(current["fee_us"],control["fee_us"],abs_tol=1e-10)
        ref=dict(case=current["name"],control=control["name"],total_fee_us=current["fee_us"],
                 relative_pct=100*(current["qps"]-control["qps"])/control["qps"])
        for v in row:
            if v.startswith("delta_"):ref[v]=current[v[6:]]-control[v[6:]]
        compare(row,ref)
    print("PASS",10*len(named),"rounded scoreboard numbers and",len(refs),"matched comparisons")
    if not final:return
    manifests=read(AN/"runs.csv")
    actual=sorted(RUNS.glob("*/run.json"))
    assert len(actual)==len(manifests)
    compact=set()
    detailed={}
    for r,m in zip(actual,manifests,strict=True):
        meta=load(r)
        assert meta["status"] in ("completed","failed")
        compare(m,dict(run=r.parent.name,status=meta["status"],command=meta["command"]))
        if meta["status"]!="completed":continue
        for q in r.parent.glob("raw/*/config.json"):
            cfg=load(q)
            if cfg["backend"]=="calendar":compact.add((r.parent.name,cfg["name"]))
            else:
                for rep in (0,1):
                    rec=load(q.parent/f"r{rep}/receipt.json")
                    for f,h in rec["outputs"].items():
                        detailed[cfg["name"],rep,Path(f).name]=h
    assert compact=={(v["run"],v["name"]) for v in main}
    for row in read(AN/"parity.csv"):
        key=row["name"],int(row["rep"]),row["file"]
        assert detailed.pop(key)==row["sha256"]
        compact_run=endpoint[key[0]]["run"]
        received=load(RUNS/compact_run/"raw"/key[0]/f"r{key[1]}/receipt.json")
        compare_sha=next(h for path,h in received["outputs"].items() if Path(path).name==key[2])
        assert row["calendar_sha256"]==compare_sha
        same=compare_sha==row["sha256"]
        assert int(row["byte_identical"])==int(same)
        if not same:
            assert key==("guard2400w75xpaired",0,"ack.u32") and "3577358" in row["difference"]
        else:assert not row["difference"]
    assert not detailed
    print("PASS",len(manifests),"run receipts and",len(read(AN/"parity.csv")),"backend hash pairs including one verified tie")


if __name__=="__main__":
    assert __debug__
    check("--final" in sys.argv)
