"""T231. Rebuild controller input bits and recompute the paired local CUDA overhead."""
from base62 import *
from statistics import median
from price62 import SCORE,GPU

def check(run):
    assert manifest(run)["status"]=="completed"
    raw=run/"raw"
    meta=load(raw/"stats.json")
    inputs=load(raw/"inputs.json")
    for path,h in inputs.items():assert digest(ROOT/path)==h
    c,=[ROOT/v for v in inputs if v.endswith("/config.json")]
    cfg=load(c)
    assert cfg["mode"] in ("water","load50")
    heavy=cfg["mode"]=="load50"
    methods=("phase","water","load50") if heavy else ("phase","water")
    lo,hi,L=(cfg[k] for k in ("low","high","lead"))
    pair=read(raw/"paired.csv")
    tests=ints(raw/"trials.csv")
    snaps=ints(raw/"snapshots.csv")
    assert len(pair)==2*len(methods) and len(tests)==26 and len(snaps)==meta["decisions"]==2884
    n=0
    for r in (0,1):
        case=c.parent/f"r{r}"
        g=ints(case/"groups.csv")
        assert len(g)==713
        cap=L
        for stage in read(case/"phase.csv"):
            kind=stage["phase"]
            if kind not in ("front","wait","pre"):continue
            flag=("front","wait","pre").index(kind)
            tick=int(stage["begin"])
            i=sum(x["end"]<=tick for x in g)
            ready=0
            if flag==1: ready=int(g[i]["ready"]<=tick)
            if flag==2: ready=int(i+1<len(g) and g[i+1]["publish"]<=tick and g[i+1]["ready"]<=tick)
            write=span=0
            if i:
                before=g[i-1]
                assert before["end"]<=tick
                write,span=before["overlap"],before["done"]-before["core"]
            if flag==0:cap=L
            elif flag==1 and not ready:cap=min(8,L)
            elif flag==2:
                tighten=ready and (not heavy or (span and write*100>=50*span))
                cap=lo if tighten else hi
            snap=dict(rep=r,seq=int(stage["seq"]),phase=flag,ready=ready,consumed=i,cap=cap,end=min(i+cap,len(g)))
            if heavy:snap.update(prev_rx=write,prev_core=span)
            assert snaps[n]==snap
            n+=1
        samples=[v for v in tests if v["rep"]==r]
        assert [s["trial"] for s in samples]==list(range(-2,11))
        assert all(v["groups"]==713 and v["decisions"]==1442 and min(v[k+"_ns"] for k in ("fixed",*methods))>0 for v in samples)
        for name in methods:
            diff=[v[name+"_ns"]-v["fixed_ns"] for v in samples[2:]]
            obs,=[x for x in pair if int(x["rep"])==r and x["name"]==name]
            assert int(obs["delta_ns"])==median(diff) and abs(float(obs["ns_per_group"])-median(diff)/713)<1e-12
            print(r,name,"ns/group paired median, min and max",*(round(fn(diff)/713,5) for fn in (median,min,max)))
    assert n==len(snaps)
    budget=load(SCORE/"stats.json")["peak_bytes"]+load(GPU/"checks.json")["bytes_used"]+40*2**20+meta["used_bytes"]
    print("conservative budget including separate feedback process",budget,(7*2**30-budget)/2**20,"MiB left")
    assert budget<=7*2**30
    print("PASS independent",n,"input/decision records; preloaded snapshots only")

if __name__=="__main__":
    assert __debug__
    check(RES/(sys.argv[1] if len(sys.argv)>1 else "cal-feedback-001"))
