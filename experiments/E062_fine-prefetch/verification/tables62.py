"""T231. Check every reported aggregate and the body of the group ledger."""
from audit62 import *
from clock62 import parse
from math import isclose
from itertools import chain
A=E/"analysis"

def diff(a,b,where):
    for key,x in b.items():
        assert key in a,(where,key)
        y=a[key]
        if isinstance(x,(int,float)):
            assert isclose(x,float(y),abs_tol=2e-8,rel_tol=2e-10),(where,key,x,y)
        else:assert str(x)==y,(where,key,x,y)

def stages(c,r,cfg,bill,ledger):
    d=c/f"r{r}"
    events=ints(d/"groups.csv")
    grants=parse(d/"grants.csv")
    fees=[v for v in ints(c/"fees.csv") if v["rep"]==r]
    old=charge("base" if cfg["slots"]==4 else "nom",r)
    price=0
    latest=0
    k=cfg["slots"]
    bill["k"]=k
    for i,(a,x,oldf,f) in enumerate(zip(events,grants,old,fees,strict=True)):
        if i:
            # The residual delay after the union of previous active intervals can
            # be attributed to missing front, physical slot, grant, or submission.
            marks=[latest]
            for time in (a["publish"],events[i-k]["end"] if i>=k else 0,x["grant"],a["first"]):
                marks.append(max(time,marks[-1]))
            route,slot,grant,send=[z-t for t,z in zip(marks,marks[1:])]
        else:route=slot=grant=send=0
        latest=max(latest,a["ready"])
        cost=a["done"]-a["core"]-f["free_ticks"]
        price+=a["overlap"]*(1-oldf["free_ticks"]/oldf["busy_ticks"])
        bill.update(released=slot,grant=grant,opening=send,publish_cost=f["publish_ticks"],
                    extra_pre=f["pre_ticks"]-oldf["pre_ticks"],extra_score=f["free_ticks"]-oldf["free_ticks"],
                    waits=1 if a["wait"] else 0)
        xrow=ledger[c.name,r,i]
        assert int(xrow["pages"])==a["pages"]
        diff(xrow,dict(name=c.name,rep=r,batch=a["batch"],group=a["group"],pages=a["pages"],active=x["active"],
                       depth=x["cap"],grant_gap_us=grant/3e6,slot_gap_us=slot/3e6,issue_gap_us=send/3e6,front_gap_us=route/3e6,
                       publish_us=f["publish_ticks"]/3e6,wait_us=a["wait"]/3e6,free_us=f["free_ticks"]/3e6,
                       overlap_us=a["overlap"]/3e6,loss_us=cost/3e6),(r,c.name,i))
    bill.update(norm_loss=price,routable=bill["route"]-fees[0]["front_ticks"])
    for x in zip(read(d/"phase.csv"),ints(d/"caps.csv"),strict=True):
        w,cap=x
        if w["phase"]=="pre":
            bill["ready_next"]+=int(cap["ready"]>0)
            bill["excess"]+=int(cap["active"]>cap["cap"])
    assert bill["released"]==bill["slot"]
    assert bill["grant"]+bill["opening"]==bill["lead"]+bill["issue"]

def report(c,cfg,parts):
    row,b=totals(parts)
    n=len(parts)*16
    data={k:cfg[k] for k in ("name","slots","mode","lead","low","high","price","fee_ns")}
    data["run"]=c.parent.parent.name
    data.update({key:row[key] for key in ("qps","mean_ms","p99_ms","useful_GBs","wire_GBs","any_pct","channel_pct","active_GBs",
                                    "peak_slots","peak_qd","cycle_us","wait_us","front_gap_us","startup_us","drain_us","within_us")})
    data.update(peak_GiB=row["peak_slots"]*4/cfg["slots"],peak_published=max(pair[0]["peak_unscored"] for pair in parts),
             route_GBs=b["rx_front"]*3000/b["routable"],groups=b["groups"]/n,bells=b["bells"]/n,
             waits_per_batch=b["waits"]/n,weighted_penalty=b["contention"]/b["rx_score"] if b["rx_score"] else 0,
             ready_next_pct=b["ready_next"]*100/b["groups"],shrink_excess_pct=b["excess"]*100/b["groups"])
    for key in ("rx_front","rx_score","rx_pre","rx_post","rx_fee","rx_wait","routable","norm_loss","extra_pre","extra_score","publish_cost"):
        data[key+"_us"]=b[key]/(3e6*n)
    for name,key in dict(front="route",pre="time_pre",post="time_post",fee="time_fee",score="time_score",
                         free="base",loss="contention",physical="released",limit="grant",issue_gap="opening").items():
        data[name+"_us"]=b[key]/(3e6*n)
    data["rx_control_us"]=(N*4096*len(parts)-b["rx_wait"]-b["rx_front"]-b["rx_score"])/(3e6*n)
    return data

def parity(cal,detail):
    logs={}
    for c in detail:
        other=cal[c.name]
        for r in (0,1):
            ref=c/f"r{r}"
            for ff in ref.glob("*"):
                m,n=digest(other/f"r{r}"/ff.name),digest(ff)
                logs[c.name,r,ff.name]=dict(calendar=m,detailed=n,equal=int(m==n))
                if m!=n:print("PARITY DIFFERENCE",c.name,r,ff.name,m,n)
    if detail:
        raw=read(A/"parity.csv")
        assert len(logs)==len(raw)
        for z in raw:
            key=z["name"],int(z["rep"]),z["file"]
            diff(z,logs.pop(key),key)
        assert not logs

def audit(final=True):
    actual=read(A/"main.csv")
    pairs=read(A/"passes.csv")
    ledger=read(A/"gaps.csv")
    pooled={x["name"]:x for x in actual}
    each={(x["name"],int(x["rep"])):x for x in pairs}
    assert len(pooled)==len(actual) and len(each)==len(pairs)==2*len(pooled)
    assert all(x["rep"]=="pooled" for x in actual)
    idx=Counter();check={}
    for x in ledger:
        key=x["name"],int(x["rep"])
        check[(*key,idx[key])]=x
        idx[key]+=1
    sources={}
    for name,x in pooled.items():
        c=RES/x["run"]/"raw"/name
        cfg=load(c/"config.json")
        assert cfg["backend"]=="calendar"
        fees=setup(c,cfg)
        parts=[]
        for r in (0,1):
            bill,lat=one(c,cfg,r,fees,check_bells=False)
            stages(c,r,cfg,bill,check)
            assert bill["groups"]==idx[name,r]
            diff(each[name,r],report(c,cfg,[(bill,lat)]),(name,r))
            parts.append((bill,lat))
        sources[name]=(c,report(c,cfg,parts),parts)
    rows={k:q[1] for k,q in sources.items()}
    base=rows["base"]
    assert abs(base["qps"]-QB)<1e-7
    for n,x in rows.items():
        fixed=max((a for a in rows.values() if a["mode"]=="fixed" and a["price"]==x["price"] and a["mean_ms"]<=10),key=lambda a:a["qps"],default=base)
        x.update(vs_base_pct=100*(x["qps"]/base["qps"]-1),fixed=fixed["name"],vs_fixed_pct=100*(x["qps"]/fixed["qps"]-1),
                 saved_loss_us=base["loss_us"]-x["loss_us"],saved_wait_us=base["wait_us"]-x["wait_us"],net_saved_us=base["cycle_us"]-x["cycle_us"])
        assert abs(x["net_saved_us"]-x["saved_loss_us"]-x["saved_wait_us"]+x["extra_pre_us"]+x["extra_score_us"]+x["fee_us"])<1e-6
        diff(pooled[n],x,n)
    print("rechecked",len(rows),"configurations,",len(pairs),"passes,",len(ledger),"group ledger entries")
    print("main table unreviewed fields",sorted(set(actual[0])-set(rows["base"])-{"rep"}))
    for price in sorted(set(x["price"] for x in rows.values())):
        eligible=[x for x in rows.values() if x["price"]==price and x["mean_ms"]<=10]
        for label,choices in [("fixed",[x for x in eligible if x["mode"]=="fixed"]),
                            ("dynamic-50",[x for x in eligible if x["mode"]!="fixed" and x["fee_ns"]==50])]:
            if not choices:continue
            best=max(choices,key=lambda a:a["qps"])
            print(price,label,best["name"],*(f"{k}={best[k]:.6f}" for k in ("qps","useful_GBs","mean_ms","p99_ms","loss_us","rx_score_us","wait_us","cycle_us")))
    dynamic=[x for x in rows.values() if x["price"]=="cal" and x["mode"]!="fixed" and x["fee_ns"]==50 and x["mean_ms"]<=10]
    for opponent in ["base",dynamic[0]["fixed"]] if dynamic else []:
        matches=[x["name"] for x in dynamic if x["qps"]>rows[opponent]["qps"] and x["loss_us"]<rows[opponent]["loss_us"]]
        print("joint throughput and contention wins vs",opponent, matches)
    if final:
        runs={x["run"]:x for x in read(A/"runs.csv")}
        folders={p.parent.name:p.parent for p in RES.glob("*/run.json")}
        assert set(runs)==set(folders)
        available={};detail=[]
        for name,d in sorted(folders.items()):
            m=manifest(d)
            assert all(m[k]==runs[name][k] for k in ("status","command"))
            if m["status"]=="completed":
                for cf in (d/"raw").glob("*/config.json"):
                    if load(cf)["backend"]=="calendar":available[cf.parent.name]=cf.parent
                    else:detail.append(cf.parent)
        assert available=={name:part[0] for name,part in sources.items()}
        parity(available,detail)
        print("rechecked",len(runs),"receipts,",len(detail),"full media cross-checks")
    return rows,each

if __name__=="__main__":
    assert __debug__
    audit("--final" in sys.argv)
