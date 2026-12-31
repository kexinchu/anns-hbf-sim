"""Independent per-batch cumulative allocation from original fees and paired CUDA observations."""
from fractions import Fraction
from functools import lru_cache
from statistics import median
import math
import re
from reference import E, BASE, TPS, CUT, read, ints, sha, source
from gpu_review import controls,projected
from scoring import measured


@lru_cache(maxsize=None)
def inputs(cal):
    gpu=E/"results/gpu-001/raw"
    data=E/"results/score-002/raw"
    files=[source(BASE/"fees.csv"),source(gpu/"cost.csv")]
    if cal: files.append(source(data/"scores.csv"))
    return ints(files[0]),controls(gpu),measured(data) if cal else {},{str(f):sha(f) for f in files}


def verify(case,config,spec,fees):
    k=config["slots"]
    cal=config["calibrated"]
    tax=config["extra_us"]
    m=re.fullmatch(r"k([0-9]+)(?:l([0-9]+))?(?:g([0-9]+))?(nom|high|zero)?",case.name)
    assert k==int(m[1]) and config["lead"]==int(m[2] or k)
    gate=config.get("gate",0)
    assert gate==int(m[3] or 0)
    assert cal==(m[4]!="nom") and tax=={"high":20,"zero":0}.get(m[4],2)
    if case.name=="k2g1":
        assert config["inputs"]=={str(BASE/"fees.csv"):sha(source(BASE/"fees.csv"))}
        base=ints(BASE/"fees.csv")
        delta=read(case/"deltas.csv")
        assert len(delta)==32
        for v in base:
            if v["group"]:
                amount=2 if v["batch"] else 0
                v["pre_ticks"]+=amount*3_000_000
                d=delta[v["rep"]*16+v["batch"]]
                assert int(d["gate_us"])==amount and int(d["groups"])==2
                assert int(d["control_us"])==int(d["score_extra_us"])==0
        assert fees==base
        return
    old,trials,millis,check=inputs(cal)
    assert config["inputs"]==check
    deltas=read(case/"deltas.csv")
    assert len(deltas)==32
    for i,delta in enumerate(deltas):
        r,b=divmod(i,16)
        a,z=old[2*i:2*i+2]
        assert a["pages"]==CUT and a["post_ticks"]==z["front_ticks"]==0
        rows=[v for v in fees if (v["rep"],v["batch"])==(r,b)]
        theory=[v for v in spec if v["batch"]==b]
        n=len(rows)
        assert n==len(theory)==int(delta["groups"])
        assert (r,b)==(int(delta["rep"]),int(delta["batch"]))
        assert sum(v["pages"] for v in rows)==a["pages"]+z["pages"]
        charge=projected(trials,k,r,b,n)
        extra=max(0,charge,tax*(n-2))
        extra_ticks=round(extra*TPS/1e6)
        gate_cost=tax if b>0 and 0<gate<n else 0
        assert int(delta.get("gate_us",0))==gate_cost
        rawtime=sum(millis[2,r,b,j] for j in range(2)) if cal else 0
        obs=[millis[k,r,b,j] for j in range(n)] if cal else []
        val=sum(obs)
        base=a["free_ticks"]+z["free_ticks"]
        target=round(base*max(1,val/rawtime)) if cal else base
        assert target>=base
        assert sum(v["free_ticks"] for v in rows)==target
        assert sum(v["pre_ticks"] for v in rows)==a["pre_ticks"]+z["pre_ticks"]+extra_ticks+gate_cost*3_000_000
        assert sum(v["publish_ticks"] for v in rows)==a["publish_ticks"]+z["publish_ticks"]
        assert sum(v["busy_ticks"] for v in rows)>=a["busy_ticks"]+z["busy_ticks"]
        uplift=0
        for j,(v,q) in enumerate(zip(rows,theory)):
            assert (v["group"],v["pages"])==(j,q["pages"])
            assert v["front_ticks"]==(a["front_ticks"] if j==0 else 0)
            assert v["post_ticks"]==(z["post_ticks"] if j+1==n else 0)
            lo=q["within"]
            hi=lo+q["pages"]
            def rate(field,x):
                return round(Fraction(min(x,CUT)*a[field],CUT))+round(Fraction(max(0,x-CUT)*z[field],z["pages"]))
            def span(f):
                return rate(f,hi)-rate(f,lo)
            def cumfree(t):
                return round(target*sum(obs[:t])/val)
            control=round(Fraction((j+1)*extra_ticks,n))-round(Fraction(j*extra_ticks,n))
            free=cumfree(j+1)-cumfree(j) if cal else span("free_ticks")
            busy=max(free,span("busy_ticks"))
            assert v["free_ticks"]==free and v["busy_ticks"]==busy
            assert v["publish_ticks"]==span("publish_ticks")
            assert v["pre_ticks"]==span("pre_ticks")+control+(gate_cost*3_000_000 if j==gate else 0)
            uplift+=busy-span("busy_ticks")
        values=dict(control_raw_ns=charge*1000*67/14.56128,control_est_us=charge,
                    control_us=extra,orig_ms=rawtime,new_ms=val,score_extra_us=(target-base)*1e6/TPS,
                    busy_extra_us=uplift*1e6/TPS)
        for field,amount in values.items():
            assert math.isclose(float(delta[field]),amount,abs_tol=1e-8,rel_tol=1e-10),(case,delta,field,amount)
