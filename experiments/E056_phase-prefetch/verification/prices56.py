"""T207. Re-pair raw controller timing by run, epoch, and same shuffled trial."""
from collections import Counter
from statistics import mean,median
import numpy as np
from base56 import *
from trace56 import manifest


def prices(run):
    m=manifest(run)
    assert m["environment"]["resource"]=="gpu"
    raw=run/"raw"
    stamps=load(raw/"inputs.json")
    assert len(stamps)==6
    for p,h in stamps.items():
        assert sha(p)==h
    s=load(raw/"stats.json")
    assert s["groups"]==96 and s["used_bytes"]+6744571904<7*2**30
    trials=ints(raw/"trials.csv")
    samples={(v["rep"],v["epoch"],v["trial"]):v for v in trials}
    paired=read(raw/"paired.csv")
    tag={(int(v["rep"]),int(v["epoch"])):v for v in paired}
    assert len(trials)==len(samples)==96*11 and len(paired)==len(tag)==96
    for k in ("phase","guard"):
        raw_diff=[]
        serial=[]
        for r in (0,1):
            counts=[(g["pages"]+255)//256 for g in group_map()]
            for epoch,n in enumerate(counts,1):
                v=tag[r,epoch]
                ns=[]
                assert n==int(v["bells"])
                for t in range(-2,9):
                    p=samples[r,epoch,t]
                    assert p["bells"]==n and min(p["control_ns"],p[k+"_ns"])>0
                    if t>=0:
                        ns.append(p[k+"_ns"]-p["control_ns"])
                        serial.append(p[k+"_ns"]/n)
                d=median(ns)
                assert int(v[k+"_raw_ns"])==d and float(v[k+"_us"])==max(0,d)/1000
                raw_diff.append(d)
        paid=[max(0,t)/1000 for t in raw_diff]
        assert abs(mean(paid)-s[k+"_us"])<1e-10
        print(k,"per group incremental us (mean median min max)",mean(paid),median(paid),min(paid),max(paid),
              "groups > 2us",sum(v>2 for v in paid),"out of",len(paid),"serial median ns/bell",median(serial))
    print("PASS",len(trials),"paired trial records including two warmups per group. Independent state provenance")
    for r in range(2):
        y=RES/"control-001/raw/base"/f"r{r}/receipt.json"
        rec=load(source(y))
        for name in ("groups.csv","phase.csv","decisions.csv"):
            p=ROOT/f"build/e056-phase/control-001/base/r{r}/{name}"
            assert stamps[str(p)]==rec["outputs"][str(p)]


if __name__=="__main__":
    assert __debug__
    RES=E/"results"
    prices(RES/"price-001")
