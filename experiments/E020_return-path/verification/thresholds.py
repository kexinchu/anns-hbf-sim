"""Necessary gates and alias diagnostic. All rates are decimal GB/s."""
from isolated import *
def baseline():
    target=next(r for r in rows(HERE/"budget.csv") if r["b"]=="64")
    old=next(r for r in rows(P/"E019_continuous-feed/results/factor-001/raw/grid.csv")
             if r["b"]=="64" and r["mode"]=="continuous_reserve")
    v={k:float(z) for k,z in target.items()}
    remain=v["old_wall_us"]/1.05-v["control_us"]-v["full_free_us"]-v["overhead_old_us"]
    print("H026",float(old["qps"])*1.05,"QPS",v["old_wall_us"]/1.05,"us, headroom",remain,"us")
    print("H027",v["min_qps_1TB"],"QPS,",v["allow_batch_us"],"us")
    # Minimum residence time times requested rate, before any bank conflict.
    minimum=1e12*20e-6/2**20
    print("FIFO minimum selected MiB",minimum,"page MiB",minimum*v["page_MB_q"]/v["unique_MB_q"])
    print("FIFO ceilings by selected MiB",[(n,n*2**20/20000) for n in (4,16,32,64)])
    return v
def front():
    source=rows(S/"raw/fit.csv")
    batch,trace,_=inputs()
    ids=[r["i"] for r in batch]
    data=np.load(D/"gpu-001/raw/trace.npz")["data"][ids]
    pr=np.load(S/"raw/projections.npz")["geometric"][ids]
    totals=np.zeros((32,2))
    for j,k in enumerate(("route1","map1","sq1")):
        c=next(r for r in source if r["b"]=="64" and r["split"]=="0" and r["stage"]==k)
        raw=float(c["other_device_ms"])
        scaled=float(c["scaled_other_ms"])
        wall=data[:,4+j]
        totals[:,0]+=np.maximum(0,wall-raw)
        totals[:,1]+=scaled*np.minimum(1,wall/raw)
    np.testing.assert_allclose(totals.sum(1),pr[:,0])
    return totals
def alias():
    batch,_,_=inputs()
    empty=bad=all_pairs=0
    for r in batch:
        a=np.fromfile(owner_path(r["i"],"owners.u64"),"u8")
        pad=np.pad(a,(0,-len(a)%1024)).reshape(-1,1024)
        inactive=(a[:1024]==0)
        bad+=int(np.bitwise_count(pad[:,inactive]).sum())
        empty+=int(inactive.sum())
        all_pairs+=int(np.bitwise_count(a).sum())
    print("gpu-001 hot operand alias",empty,"inactive rows,",bad,"of",all_pairs,"pairs",bad/all_pairs)
    assert (bad,all_pairs)==(34325646,71473003)
if __name__=="__main__":
    b=baseline()
    host,device=front().mean(0)*1000
    print("Unscaled front host estimate and full-SM device time, us",host,device)
    for s in (.25,.375,.5,.625,.75,.875):
        control=host+10+device/(1-s)
        print("SM",s,"front us",control,"extra front budget us",b["allow_batch_us"]-control,
              "full-device score budget us",b["allow_batch_us"]*s,
              "source proxy budget ms",b["allow_batch_us"]*.001*s*67/14.56128)
    alias()
