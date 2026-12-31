"""Optimistic dual bound for the fixed serial compute stream and measured per-group fees."""
from fractions import Fraction
from reference import BASE, TPS, N, USE, ints


def floor_ticks(fees,groups):
    assert len(fees)==len(groups)
    front1=next(f["front_ticks"] for f in fees if f["batch"]==1)
    # Before receiving the first group, only the second front can hide GPU idleness.
    # The earliest reception here ignores publication, sense, transport and API latency.
    min_wait=max(0,fees[0]["pages"]*4096-front1)
    assert groups[0]["wait"]>=min_wait
    noncore=sum(f["front_ticks"]+f["pre_ticks"]+f["post_ticks"] for f in fees)
    free=sum(f["free_ticks"] for f in fees)
    dry=fees[0]["front_ticks"]+fees[-1]["pre_ticks"]+fees[-1]["post_ticks"]
    assert groups[0]["publish"]<=min(g["first"] for g in groups)
    assert groups[-1]["start"]>=max(g["ready"] for g in groups)
    need=N*4096+dry-noncore-min_wait
    assert sum(g["overlap"]+g["wait"] for g in groups)>=need+min_wait
    wedges=[]
    for g,f in zip(groups,fees):
        b=f["busy_ticks"]
        price=Fraction(b-f["free_ticks"],b)
        assert g["overlap"]<=b+1
        assert abs(g["done"]-g["core"]-f["free_ticks"]-price*g["overlap"])<=1
        wedges.append((price,b+1))
    # At a marginal price p the dual of the relaxed overlap placement yields
    # p*need - sum_i cap_i*[p-loss_i]_+. Pick the maximizing weighted breakpoint.
    missing=need
    p=0
    for price,cap in sorted(wedges):
        if missing<=0:break
        missing-=cap
        p=price
    if missing>0:p=1
    assert 0<=p<=1
    charge=p*need-sum(cap*max(0,p-lam) for lam,cap in wedges)
    assert charge>=0
    wall=noncore+free+min_wait+int(charge)-len(wedges)
    assert wall<=groups[-1]["end"]
    return wall


def rates(ticks):
    return dict(optimistic_GBs=2*USE*TPS/ticks/1e9,optimistic_qps=2048*TPS/ticks,
                cycle_floor_us=ticks/(32*TPS)*1e6)


if __name__=="__main__":
    fees=ints(BASE/"fees.csv")
    ticks=sum(floor_ticks([f for f in fees if f["rep"]==r],ints(BASE/f"r{r}/groups.csv")) for r in range(2))
    print("E053 fit320",rates(ticks))
