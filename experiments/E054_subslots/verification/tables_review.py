"""Compare all published CSV columns with independent reconstructions from raw group clocks."""
from collections import Counter
import csv
from pathlib import Path
from statistics import mean
from math import isclose
import sys
from reference import E, N, BASE, load, read, ints, layout
from events import clock,summary
from ceiling import floor_ticks,rates
from price_review import verify

A=E/"analysis"
R=E/"results"
V=Path(__file__).resolve().parent


def compare(actual,expected,tag):
    assert set(actual)==set(expected),(tag,set(actual).symmetric_difference(expected))
    for key,value in expected.items():
        if isinstance(value,str) or isinstance(value,bool):good=str(value)==actual[key]
        else:good=isclose(float(actual[key]),value,abs_tol=2e-8,rel_tol=1e-10)
        assert good,(tag,key,actual[key],value)


def gaps(g,fees,k,lead,gate,rep,name):
    right=g[0]["first"]
    for i,v in enumerate(g):
        b=v["batch"]
        j=v["group"]
        # Independent partition into sub-intervals by testing the applicable
        # release predicates using the time at the left end of each region.
        limits=[("front_gap",v["publish"]),("slot",g[i-k]["end"] if i>=k else 0),
                ("lead_gap",g[i-lead]["end"] if i>=lead else 0),
                ("gate_gap",g[i-j-1]["end"] if gate and b and j>=gate else 0)]
        ledger=Counter()
        if right<v["first"]:
            time=sorted({right,v["first"]}|{t for _,t in limits if right<t<v["first"]})
            for lo,hi in zip(time,time[1:]):
                blocker=next((col for col,t in limits if t>lo),"issue_gap")
                ledger[blocker]+=hi-lo
        right=max(right,v["ready"])
        ledger["wait"]=v["wait"]
        ledger["contention"]=v["done"]-v["core"]-fees[i]["free_ticks"]
        record=dict(case=name,rep=rep,batch=b,group=j)
        record.update({col+"_us":ledger[col]/3e6 for col in ("front_gap","slot","lead_gap","gate_gap","issue_gap","wait","contention")})
        yield record


def check(final):
    counts=[sum(x["pages"] for x in ints(BASE/"fees.csv") if x["batch"]==b and x["rep"]==0) for b in range(16)]
    assert sum(counts)==N
    wanted={}
    master={}
    for run in sorted(R.glob("*/run.json")):
        r=load(run)
        master[run.parent.name]=r
        if r["status"]!="completed" or run.parent.name.startswith("parity-"): continue
        for cfg in sorted((run.parent/"raw").glob("*/config.json")):
            o=load(cfg)
            if o["backend"]=="calendar":
                key=(run.parent.name,cfg.parent.name)
                wanted[key]=cfg.parent
    runs=read(A/"runs.csv")
    if final:
        assert len(runs)==len(master)
        for row in runs:
            q=master[row["run"]]
            assert q["status"] in ("completed","failed")
            compare(row,dict(run=q["run_id"],status=q["status"],command=q["command"]),q["run_id"])
    pooled=read(A/"main.csv")
    passes=read(A/"passes.csv")
    allgaps=read(A/"gaps.csv")
    per_pass={(v["run"],v["name"],int(v["rep"])):v for v in passes}
    by_group={(v["case"],int(v["rep"]),int(v["batch"]),int(v["group"])):v for v in allgaps}
    assert len(per_pass)==len(passes)==2*len(pooled)
    assert len(by_group)==len(allgaps)
    if final: assert set(wanted)=={(v["run"],v["name"]) for v in pooled}
    audit=[]
    for row in pooled:
        run,name=row["run"],row["name"]
        case=wanted[run,name]
        cfg=load(case/"config.json")
        k,lead,gate=cfg["slots"],cfg["lead"],cfg.get("gate",0)
        spec=layout(counts,k,full=name=="fp32")
        fee=ints(case/"fees.csv")
        if k!=2 or gate:verify(case,cfg,spec,fee)
        delta=read(case/"deltas.csv") if k>2 or gate else []
        traces=[]
        floors=0
        for r in (0,1):
            rows=ints(case/f"r{r}/groups.csv")
            stats=load(case/f"r{r}/stats.json")
            prices=[q for q in fee if q["rep"]==r]
            for value in gaps(rows,prices,k,lead,gate,r,name):
                ix=(name,r,value["batch"],value["group"])
                compare(by_group.pop(ix),value,ix)
            bill,lat=clock(rows,prices,spec,k,lead,stats,gate=gate)
            floors+=floor_ticks(prices,rows)
            traces.append((bill,lat,stats))
        for key in (0,1,"pooled"):
            source_row=row if key=="pooled" else per_pass[run,name,key]
            sample=traces if key=="pooled" else [traces[key]]
            cost=[val for val in delta if key=="pooled" or int(val["rep"])==key]
            total=Counter()
            latency=[]
            for bill,lat,_ in sample:
                total.update(bill)
                latency.extend(lat)
            data=summary(total,latency)
            extras={c:data.pop(c) for c in ("active_GBs","pre_us","post_us")}
            for a,z in (("lead_us","lead_gap_us"),("gate_us","gate_gap_us"),("overlap_us","rx_core_us")):
                data[z]=data.pop(a)
            data.update(run=run,name=name,rep=key,slots=k,lead=lead,gate=gate,calibrated=cfg["calibrated"],
                        tax_us=cfg["extra_us"],groups=len(spec)/16,peak_slots=max(z["peak_slots"] for _,_,z in sample),
                        bells=sum(z["bells"] for _,_,z in sample)/len(latency))
            data["peak_GiB"]=data["peak_slots"]*(2**20//k)*4096/2**30
            data["active_GBs"]=extras["active_GBs"]
            for c in ("control_us","gate_us","control_est_us","score_extra_us"):
                data["extra_"+c]=sum(float(a.get(c,0)) for a in cost)/len(latency)
            if key=="pooled":
                for ref,den in (("fit320",43039.876060746574),("fp32",38955.223974425004)):
                    data["vs_"+ref+"_pct"]=100*(data["qps"]/den-1)
                audit.append(dict(run=run,name=name,**{c:data[c] for c in ("qps","useful_GBs","wire_GBs","any_pct","channel_pct","cycle_us")},
                                  **extras,**rates(floors)))
            compare(source_row,data,(run,name,key))
    assert not by_group
    print("PASS",len(pooled),"pooled rows",len(passes),"per-pass rows",len(allgaps),"individual group records")
    for x in sorted(audit,key=lambda v:-v["qps"])[:6]:
        print(x["name"],"QPS",round(x["qps"],4),"effective GB/s",round(x["useful_GBs"],4),"conditional upper bound",round(x["optimistic_GBs"],4))
    if final:
        with (V/"bounds.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(audit[0]))
            writer.writeheader()
            writer.writerows(audit)
        print("PASS",len(runs),"manifest rows",sum(r["status"]=="failed" for r in master.values()),"failures retained")
        print("Maximum optimistic GB/s",max(v["optimistic_GBs"] for v in audit))


if __name__=="__main__":
    assert __debug__
    check("--final" in sys.argv)
