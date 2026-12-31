"""Independent fixed-work bound. Exact linear relaxation by sorted loss rates."""
from fractions import Fraction
from base56 import BASE,TPS,N,USE,old_prices,ints,load,rates,QB,BW


def lower(fees, startup):
    # Without knowing the result of any dynamic decision, the first group can't
    # arrive until it has been published and there is at least one sense delay.
    must=fees[0]["publish_ticks"]+6_000_000 if startup else 0
    dry=fees[0]["front_ticks"]+must+fees[-1]["pre_ticks"]+fees[-1]["post_ticks"]
    floor_wait=max(0,fees[0]["pages"]*4096+must-fees[3]["front_ticks"])
    nominal=sum(f["front_ticks"]+f["pre_ticks"]+f["post_ticks"] for f in fees)
    work=sum(f["free_ticks"] for f in fees)
    required=max(0,N*4096+dry-nominal-floor_wait)
    choices=sorted((Fraction(v["busy_ticks"]-v["free_ticks"],v["busy_ticks"]),v["busy_ticks"]+1)
                   for v in fees)
    # Permitting overlap with arbitrary groups in this order can only improve the
    # achievable time. A tick of wait saves less than one tick of overlap loss.
    left=required
    cost=Fraction(0)
    for price,cap in choices:
        use=min(cap,left)
        cost+=use*price
        left-=use
    assert not left and all(0<=l<1 for l,c in choices)
    wall=nominal+work+floor_wait+int(cost)-len(fees)
    return wall


def bound(added_us, startup=True):
    total=0
    for r in range(2):
        fees=old_prices(r)
        for f in fees:f["pre_ticks"]+=round(added_us*TPS/1e6)
        total+=lower(fees,startup)
    return rates(total)


if __name__=="__main__":
    assert __debug__
    assert abs(bound(0,False)["optimistic_GBs"]-1991.686095541432)<1e-8
    for startup in (False,True):
        for price in (0,2,20):
            lim=bound(price,startup)
            print(f"startup={startup} per-group pre +{price} us: {lim['optimistic_qps']:.6f} QPS, "
                  f"{lim['optimistic_GBs']:.6f} useful GB/s, at most {(lim['optimistic_qps']/QB-1)*100:.5f}% above E054")
            assert lim["optimistic_GBs"]<2000
    print(f"The target needs {2e12/(USE/1024):.6f} QPS or {USE/16/2e6:.6f} us/batch")
    print("PASS upper bound excludes 2 TB/s under unchanged work and the listed restrictions")
