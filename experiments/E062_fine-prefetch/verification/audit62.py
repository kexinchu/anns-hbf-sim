"""T231: independent grouped re-accounting without rerunning either performance clock."""
from base62 import *
from clock62 import states,bells,clock,summary
from price62 import charge,roof,PRICE,SCORE,SQ,GPU,piece
import re

def setup(case,cfg):
    name=case.name
    if name=="base":
        assert (cfg["slots"],cfg["mode"],cfg["lead"],cfg["low"],cfg["high"],cfg["fee_ns"],cfg["price"])==(4,"fixed",3,3,3,0,"orig")
    else:
        m=re.fullmatch(r"(nom|flat|cal|zero)-([lpwab])(\d+)(?:-(\d+))?(?:s(\d+))?",name)
        assert m and cfg["slots"]==64 and cfg["price"]==m[1]
        assert cfg["mode"]==dict(l="fixed",p="phase",w="water",a="load50",b="load80")[m[2]]
        assert (cfg["low"],cfg["high"])==(int(m[3]),int(m[4] or m[3]))
        assert cfg["lead"]==(int(m[3]) if m[2]=="l" else 16)
        assert cfg["fee_ns"]==int(m[5] or (0 if m[2]=="l" else 50))
    assert cfg["name"]==name and cfg["backend"] in ("calendar","detailed")
    old=cfg["price"]
    kind={"orig":"base","flat":"nom","zero":"zero","cal":"fees","nom":"nom"}[old]
    orig=COST if kind=="base" else PRICE/(kind+".csv")
    assert ROOT/cfg["price_source"]==orig
    assert digest(orig)==cfg["price_sha"]
    assert digest(case/"fees.csv")==cfg["fees_sha"]
    assert digest(GPU/"checks.json")==cfg["calibration_sha"]
    assert digest(D/"results/score-002/raw/keys.npz")==cfg["original_answer_sha"]
    fee=ints(case/"fees.csv")
    if old=="flat":
        desired=ints(orig)
        count=Counter((v["rep"],v["batch"]) for v in desired)
        for v in desired:
            n=count[v["rep"],v["batch"]]
            j=v["group"]
            v["pre_ticks"]+=piece(6_000_000*(n-3),j,j+1,n)
        assert fee==desired
    else:assert cfg["price_sha"]==cfg["fees_sha"]
    return fee

def one(case,cfg,rep,fee,*,check_bells=True):
    here=case/f"r{rep}"
    k,lead=cfg["slots"],cfg["lead"]
    sched=cfg["fee_ns"]*3000
    old=D.parent.parent/f"build/e054-subslots/gpu-001/k4/commands{rep}.bin"
    rec=load(case/f"receipt{rep}.json")
    args=rec["command"]
    exe=Path(args[0])
    assert exe.parent.parent.parent==RES and exe.name=="replay"
    assert rec["returncode"]==0 and not rec["stderr"] and rec["started"]<=rec["finished"]
    assert args[1:]==list(map(str,[cfg["backend"],k,lead,rep,old,case/"fees.csv",here,cfg["mode"],cfg["low"],cfg["high"],sched]))
    assert set(rec["inputs"])==set(map(str,(exe,old,case/"fees.csv",GPU/"checks.json")))
    assert {Path(p).name for p in rec["outputs"]}=={"caps.csv","grants.csv","phase.csv","groups.csv","stats.json","bells.csv","proof.csv"}
    for f,h in {**rec["inputs"],**rec["outputs"]}.items():assert digest(Path(f))==h,f
    proof=read(here/"proof.csv")[0]
    assert proof["sq"]==rec["expected_sq"]==digest(SQ/f"k{k}/commands{rep}.bin")
    stats=load(here/"stats.json")
    assert stats["drained"] and (stats["rep"],stats["tr_us"])==(rep,2)
    assert stats["pages"]==stats["senses"]==stats["cq_retired"]==stats["delivered"]==N
    assert stats["cache_hits"]==0 and 0<stats["peak_qd"]<=20_000 and 0<stats["peak_sink"]<=stats["peak_qd"]
    if k==4:
        oldrec=load(source(P/f"results/control-001/raw/base/r{rep}/receipt.json"))
        for path,h in oldrec["outputs"].items():
            name=Path(path).name
            if name.endswith(".u32"): assert proof[Path(name).stem]==h
            elif name!="decisions.csv":assert digest(here/name)==h
    g=ints(here/"groups.csv")
    f=[v for v in fee if v["rep"]==rep]
    final=[dict(v,pre_ticks=v["pre_ticks"]+sched) for v in f]
    total,lat=clock(g,final,spec(k),k,lead,stats)
    extra=states(here,g,f,stats,lead,cfg["mode"],cfg["low"],cfg["high"],sched)
    assert extra["rx_score"]==total["overlap"] and extra["time_score"]==total["base"]+total["contention"]
    assert extra["time_pre"]+extra["time_fee"]+extra["time_post"]==total["control"]
    assert extra["time_front"]==total["route"] and extra["time_wait"]==total["wait"]
    assert extra["time_fee"]==len(f)*sched
    total.update(extra)
    total.update(bells=stats["bells"],peak_slots=stats["peak_slots"],peak_qd=stats["peak_qd"],
                 roof=roof(f,sched),pages=N)
    assert total["wall"]>=total["roof"]
    if check_bells:assert bells(here/"bells.csv",g)==stats["bells"]
    return total,lat

def totals(pairs):
    bill=Counter()
    lat=[]
    for p,z in pairs:bill.update(p);lat.extend(z)
    m=summary(bill,lat)
    n=len(lat)
    for k in ("time_fee","time_score","rx_front","rx_score","rx_post","rx_wait","rx_pre","rx_fee"):
        m[k+"_us"]=bill[k]/(3e6*n)
    m.update(peak_slots=max(v["peak_slots"] for v,x in pairs),peak_qd=max(v["peak_qd"] for v,x in pairs),
             optimistic_GBs=len(pairs)*USE*TPS/1e9/bill["roof"],overcap_windows=bill["overcap_windows"])
    assert abs(m["cycle_us"]-sum(m[k+"_us"] for k in ("route","control","time_score","wait")))<1e-8
    return m,bill

def catalog(runs,check_bells=True):
    book={};counts=Counter()
    for rid in runs:
        run=RES/rid
        if manifest(run)["status"]!="completed":continue
        for conf in sorted((run/"raw").glob("*/config.json")):
            case=conf.parent
            cfg=load(conf)
            fees=setup(case,cfg)
            passes=[one(case,cfg,r,fees,check_bells=check_bells) for r in (0,1)]
            row,bill=totals(passes)
            rows=[totals([p])[0] for p in passes]
            book[rid,case.name]=row,rows,cfg
            for k in ("pages","groups","stages","bells","overcap_windows"):counts[k]+=bill[k]
            print(case.name,cfg["backend"],f'{row["qps"]:.4f} QPS, {row["useful_GBs"]:.5f} GB/s, duty {row["any_pct"]:.4f}%, contention {row["contention_us"]:.4f}, wait {row["wait_us"]:.4f}, peak slots {row["peak_slots"]}, mean {row["mean_ms"]:.6f}, P99 {row["p99_ms"]:.6f}')
    print("PASS",len(book),"cases","including detailed runs",dict(counts),"all doorbell records independently checked",check_bells)
    return book

if __name__=="__main__":
    assert __debug__
    names=sys.argv[1:] or sorted(x.parent.name for x in RES.glob("*/run.json"))
    catalog(names)
