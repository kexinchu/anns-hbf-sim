"""T207 offline review of E056. Does not invoke simulator or experiment analysis."""
from base56 import *
from trace56 import manifest,digest,verify_phases,decisions,packets
from bound56 import lower
from lifetime56 import clock
from collections import Counter
import re
from fractions import Fraction
import csv
BIG=ROOT/"build/e056-phase"
RES=E/"results"


def check_setup(c,config):
    assert config["name"]==c.name and (config["slots"],config["lead"],config["gate"])==(4,3,0)
    assert digest(str(c/"fees.csv"))==config["price_sha"]==digest(str(COST)) and config["original_fees"]==str(COST)
    assert config["score_keys"]==digest(str(D/"results/score-002/raw/keys.npz"))
    assert config["backend"] in ("calendar","detailed")
    name,_,tax=c.name.partition("x")
    if tax in ("phase","guard","paired"):
        src=source(RES/"price-001/raw/paired.csv")
        assert config["paired"] and config["measurements"]==str(src) and config["measurements_sha"]==sha(src)
        tariff=config["mode"] if tax=="paired" else tax
        assert tariff==config["tariff"]
        extra=ints(c/"extra.csv")
        assert len(extra)==96
        for n,(f,x) in enumerate(zip(extra,read(src),strict=True)):
            r,i=divmod(n,48)
            assert r==int(x["rep"]) and i+1==int(x["epoch"])
            assert f==dict(rep=r,batch=i//3,group=i%3,fee_ticks=max(0,int(x[tariff+"_raw_ns"]))*3000)
        mean=sum(x["fee_ticks"] for x in extra)/96
        assert config["fee_ticks"]==mean and abs(config["fee_us"]-mean/3e6)<1e-10
    else:
        price=0 if c.name=="base" else int(tax or 2)
        assert config["fee_us"]==price and config["fee_ticks"]==3_000_000*price
    if name.startswith("match"):
        assert config["mode"]=="static" and config["source_case"]==name[5:]
        prior=RES/config["source_id"]/"raw"/config["source_case"]
        assert load(source(prior/"config.json"))["backend"]=="calendar"
        for r in (0,1):
            budget=load(source(prior/f"r{r}/budget.json"))
            assert config["periods"][r]==round(Fraction(budget["reservation_ticks"],N))
    else:
        m=re.fullmatch(r"(base|static|phase|ahead|guard|cross)([0-9]+)?(?:w([0-9]+))?",name)
        assert m and m[1]==config["mode"] and int(m[3] or 0)==config["watermark"]
        assert config["periods"]==[3*int(m[2] or 1000)]*2


def per_pass(c,cfg,rep,full=True):
    run=c.parent.parent.name
    own=c/f"r{rep}"
    path=BIG/run/c.name/f"r{rep}"
    rec=load(own/"receipt.json")
    stats=load(own/"stats.json")
    assert rec["returncode"]==0 and not rec["stderr"] and rec["started"]<=rec["finished"]
    args=rec["command"]
    exe=Path(args[0])
    assert exe.is_relative_to(RES) and exe.name=="replay" and source(exe)==exe
    mode,pct,period,fee=cfg["mode"],cfg["watermark"],cfg["periods"][rep],cfg["fee_ticks"]
    final_arg=c/"extra.csv" if cfg.get("paired") else fee
    prices=[v["fee_ticks"] for v in ints(c/"extra.csv") if v["rep"]==rep] if cfg.get("paired") else [fee]*48
    assert args[1:]==list(map(str,[cfg["backend"],4,3,rep,SOURCE/f"commands{rep}.bin",c/"fees.csv",path,mode,period,pct,final_arg]))
    assert set(rec["inputs"])=={args[v] for v in ((0,5,6,11) if cfg.get("paired") else (0,5,6))}
    assert {Path(x).name for x in rec["outputs"]}=={"groups.csv","stats.json","phase.csv","ack.u32","bells.csv","decisions.csv","send_dt.u32","ack_dt.u32"}
    if full:
        for file,h in {**rec["inputs"],**rec["outputs"]}.items():
            assert digest(file)==h,file
        for name in ("phase.csv","stats.json","groups.csv"):
            assert digest(str(path/name))==digest(str(own/name))
    if c.name=="base":
        receipt=load(source(BASE/f"r{rep}/receipt.json"))
        for file,h in receipt["outputs"].items(): assert h==digest(str(path/Path(file).name))
    g=ints(own/"groups.csv")
    assert stats["drained"] and (stats["rep"],stats["tr_us"])==(rep,2)
    assert stats["pages"]==stats["senses"]==stats["cq_retired"]==stats["delivered"]==N
    assert 1<=stats["peak_slots"]<=3 and stats["cache_hits"]==0 and 0<stats["peak_qd"]<=20_000
    old=old_prices(rep)
    final=[dict(f,pre_ticks=f["pre_ticks"]+x) for f,x in zip(old,prices,strict=True)]
    bill,lat=clock(g,final,group_map(),4,3,stats)
    bill.update(roof=lower(final,True),fee=sum(prices),bells=stats["bells"],pages=N)
    phases=read(own/"phase.csv")
    dec=load(own/"budget.json")
    if full:
        bells=ints(path/"bells.csv")
        bells_checked(path/"bells.csv",g,final,3,stats)
        send=np.cumsum(np.fromfile(path/"send_dt.u32","<u4"),dtype=np.int64)
        ack=np.cumsum(np.fromfile(path/"ack_dt.u32","<u4"),dtype=np.int64)
        ordinal=np.memmap(path/"ack.u32",dtype="<u4",mode="r")
        depth=stats["peak_qd"]
        assert np.all(send[depth:]>=ack[:N-depth]) and np.any(send[depth-1:]<ack[:N-depth+1])
        bill.update(verify_phases(phases,g,old,prices,send,ack,ordinal))
        delay,out=decisions(path,dec,phases,g,bells,send,ack,ordinal,mode,period,pct)
        bill.update(out)
        wait,count=packets(send,ack,ordinal,g,final,bells,delay)
        bill.update(held=wait,holds=count)
    else:
        for p in phases:
            tag=p["phase"]
            for metric,field in [("rx","rx"),("late","late_acks")]:bill[metric+"_"+tag]+=int(p[field])
            bill["issued_"+tag]+=int(p["issued1"])-int(p["issued0"])
            bill["acked_"+tag]+=int(p["acked1"])-int(p["acked0"])
            bill["time_"+tag]+=int(p["end"])-int(p["begin"])
        bill.update(reserved=dec["reservation_ticks"],slow_pages=dec["slow_pages"])
    assert bill["rx_score"]==bill["overlap"]
    assert bill["wall"]>=bill["roof"]
    return bill,lat


def totals(pairs):
    bill=Counter()
    lat=[]
    for b,z in pairs:bill.update(b);lat.extend(z)
    d=summary(bill,lat)
    d.update(optimistic_GBs=USE*len(pairs)*TPS/1e9/bill["roof"],
             held_us=bill["held"]/3e6/len(lat),slow_pct=100*bill["slow_pages"]/bill["pages"],
             slow_same_pct=100*bill["slow_same_batch"]/bill["pages"])
    d.update({k+"_us":bill[k]/3e6/len(lat) for k in ("rx_front","rx_score","rx_wait","rx_pre","rx_post","rx_fee")})
    return d,bill


def collect56(selected):
    tally=Counter()
    allrows={}
    for item in selected:
        run=RES/item
        m=manifest(run)
        if m["status"]!="completed":continue
        for path in sorted((run/"raw").glob("*/config.json")):
            c=path.parent
            cfg=load(path)
            check_setup(c,cfg)
            samples=[per_pass(c,cfg,r) for r in (0,1)]
            d,b=totals(samples)
            if c.name=="base":
                assert abs(d["qps"]-QB)<1e-8 and abs(d["useful_GBs"]-BW)<1e-8
            assert d["mean_ms"]<=10
            keys="qps useful_GBs wire_GBs any_pct wait_us contention_us held_us slow_pct slow_same_pct".split()
            print(item,c.name," ".join(k+"="+format(d[k],".5f") for k in keys))
            tally.update(cases=1,passes=2,phases=2*256,decisions=b["bells"],pages=b["pages"])
            allrows[item,c.name]=(d,samples,cfg)
    for (run,name),(d,samples,cfg) in allrows.items():
        if cfg["backend"]=="detailed":
            matches=[n for (n,a),z in allrows.items() if z[2]["backend"]=="calendar" and a==name]
            if not matches:
                matches=[f.parents[2].name for f in RUNS.glob(f"*/raw/{name}/config.json")
                         if load(f)["backend"]=="calendar" and load(f.parents[2]/"run.json")["status"]=="completed"]
            assert matches
            for r in (0,1):
                path=BIG/run/name/f"r{r}"
                for f in path.iterdir():
                    other=BIG/matches[0]/name/f"r{r}"/f.name
                    if digest(str(f))!=digest(str(other)):
                        # Record the one observed same-epoch transposition. No blanket
                        # exclusion of ACKs. Compare each stream independently above.
                        assert (run,matches[0],name,r,f.name)==("paired-detail-001","paired-001","guard2400w75xpaired",0,"ack.u32")
                        compact,detail=[np.fromfile(q,"<u4") for q in (other,f)]
                        diff=np.flatnonzero(compact!=detail)
                        assert diff.tolist()==[3577358,3577359]
                        assert compact[diff].tolist()==[3577961,3577568] and np.array_equal(compact[diff],detail[diff[::-1]])
                        ends=np.cumsum(np.fromfile(path/"ack_dt.u32","<u4"),dtype=np.int64)
                        assert ends[diff].tolist()==[21633374276,21633378372]
                        sq=np.memmap(SOURCE/"commands0.bin",dtype="<u4",mode="r").reshape(-1,4)
                        assert sq[compact[diff],3].tolist()==[15,15]
                        assert (sq[compact[diff],2]%16).tolist()==[14,3]
                        group=ints(path/"groups.csv")[14]
                        assert max(ends[diff])<group["ready"]<=group["start"]
                        print("EXCEPTION",run,name,r,f.name,"only same-epoch adjacent swap",diff.tolist(),
                              "compact ordinals",compact[diff].tolist(),"ACK ticks",ends[diff].tolist(),"epoch",15,
                              "order hashes",digest(str(other)),digest(str(f)))
            print("PASS detailed vs calendar both passes for times, decisions, counters and performance",name)
    print("PASS",dict(tally))
    return allrows


if __name__=="__main__":
    assert __debug__
    collect56(sys.argv[1:] or sorted(p.parent.name for p in RUNS.glob("*/run.json")))
