"""T231. Discrete threshold where even perfect overlap can no longer match K4."""
from price62 import *

# FEE = max(measured paired control, floor_ns * number of extra groups).
# Preserve the same occupied and free times as the calibrated case.
@lru_cache(maxsize=None)
def budget(rep):
    c=charge("fees",rep)
    w=charge("nom",rep)
    cost=read(PRICE/"deltas.csv")
    groups=[]
    for i in range(16):
        idx=[j for j,v in enumerate(w) if v["batch"]==i]
        parts=[dict(c[j],pre_ticks=w[j]["pre_ticks"]) for j in idx]
        groups.append((round(float(cost[rep*16+i]["control_est_us"])*3e6),parts))
    return groups

def repriced(rep,ns):
    rows=[]
    for paired,g in budget(rep):
        n=len(g)
        surcharge=max(paired,ns*3000*(n-3))
        for j,v in enumerate(g):
            rows.append(dict(v,pre_ticks=v["pre_ticks"]+piece(surcharge,j,j+1,n)))
    return rows

def limit(floor,sched):
    wall=sum(roof(repriced(r,floor),sched*3000) for r in (0,1))
    return 2048*TPS/wall

if __name__=="__main__":
    assert __debug__
    for rep in (0,1):
        assert repriced(rep,0)==charge("zero",rep)
        assert repriced(rep,2000)==charge("fees",rep)
    for fee in (0,50,250):
        lo,hi=0,2000
        assert limit(lo,fee)>QB>=limit(hi,fee)
        while hi-lo>1:
            m=(lo+hi)//2
            if limit(m,fee)>QB:lo=m
            else:hi=m
        print(f"Extra control {fee} ns per scored group. Per additional group control floor {lo} ns -> {limit(lo,fee):.6f} upper QPS; {hi} ns -> {limit(hi,fee):.6f} upper QPS.")
        assert limit(lo,fee)>QB>=limit(hi,fee)
    print("PASS endpoint consistency; these are necessary, not sufficient, control budgets.")
