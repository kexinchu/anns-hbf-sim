"""T197. Account independently for all SQ windows, CQ order, slot lifetimes and time units."""
from collections import Counter
from fractions import Fraction
import numpy as np
from reference import N, USE, TPS, ints, load, layout, BASE, keys_and_pages


def ack_checks(ackfile, groups):
    ack=np.memmap(ackfile,"<u4","r")
    assert len(ack)==N and int(ack.max())<N and np.all(np.bincount(ack)==1)
    # The credit limit applies to commands through serial landing, not only HBF sends.
    order=np.arange(N,dtype=np.uint32)
    assert np.all(ack < order+20_000)
    inverse=np.empty_like(order)
    inverse[ack]=order
    starts=np.cumsum([0]+[g["pages"] for g in groups[:-1]])
    order_last=np.maximum.reduceat(inverse,starts)
    # Last PDU of each group must follow observed ACK order. The sink requires at least
    # 4096 ticks per landed page even between distinct group-completion timestamps.
    release=[(0,groups[0]["first"])]+sorted((int(v)+1,g["ready"]) for v,g in zip(order_last,groups))
    for (n,x),(m,y) in zip(release,release[1:]):
        assert n<m and (m-n)*4096<=y-x
    assert release[-1][0]==N


def bells_checked(path, groups, fees, depth, stats, gate=0):
    rows=ints(path)
    assert len(rows)==stats["bells"]
    activated=pos=idx=0
    earliest=0
    for i,(g,c) in enumerate(zip(groups,fees)):
        if i>=depth:
            earliest=groups[i-depth]["end"]
        if gate and g["batch"] and g["group"]>=gate:
            earliest=max(earliest,groups[i-g["group"]-1]["end"])
        activated=max(activated,g["publish"],earliest)+c["publish_ticks"]
        if "visible" in g: assert g["visible"]==activated
        for n in range(0,g["pages"],256):
            o=rows[idx]
            size=min(g["pages"]-n,256)
            assert (o["epoch"],o["first_ordinal"],o["count"])==(i+1,pos,size)
            assert o["visible_ticks"]==activated<=o["consume_ticks"]<=g["last"]
            if n==0: assert o["consume_ticks"]==g["first"]
            if pos: assert o["consume_ticks"]>=last+3000
            last=o["consume_ticks"]+(size-1)*3000
            pos+=size
            idx+=1
        assert g["last"]>=last
        last=g["last"]
    assert idx==len(rows) and pos==N


def clock(groups,fees,spec,k,depth,s,*,check_layout=True,gate=0):
    assert 1<=depth<=k and len(groups)==len(fees)==len(spec)
    assert s["peak_qd"]==20_000 and s["peak_slots"]<=depth
    assert s["pages"]==N and s["wire_any_ps"]>0
    assert s["rx_ticks"]==N*4096 and s["link_busy_ps"]==N*21334
    assert s["wire_any_ps"]<=s["link_busy_ps"]<=s["wire_any_ps"]*16
    end=0
    batches={}
    bill=Counter()
    lat=[]
    timeline=[]
    hbf=[]
    max_slots=0
    slack=0
    for i,(g,c,q) in enumerate(zip(groups,fees,spec)):
        b,j=q["batch"],q["group"]
        for field in ("batch","group","pages"):
            assert g[field]==q[field]==c[field]
        if check_layout:
            for field in ("epoch","slot","offset","dest"):
                assert g[field]==q[field],(i,field,g,q)
        if i>=k:
            assert q["slot"]==spec[i-k]["slot"]
            assert groups[i-k]["end"]<=g["first"]
        if i>=depth: assert groups[i-depth]["end"]<=g["first"]
        if gate and b and j>=gate: assert g["first"]>=batches[b-1]
        assert g["admit"]==(0 if b<2 else batches[b-2])
        assert g["admit"]<=g["front"]<g["publish"]<=g["first"]<g["last"]<g["ready"]<=g["start"]
        assert g["publish"]-g["front"]==fees[i-j]["front_ticks"]
        if i: assert g["first"]>=groups[i-1]["last"]+3000
        if j:
            assert all(g[v]==groups[i-1][v] for v in ("admit","front","publish"))
            assert c["front_ticks"]==0
        else:
            assert g["front"]==(groups[0]["publish"] if b==1 else g["admit"])
            timeline.append((g["front"],g["publish"]))
        if i+1==len(spec) or spec[i+1]["group"]==0:
            batches[b]=g["end"]
            lat.append(g["end"]-g["admit"])
        else:
            assert c["post_ticks"]==0
        assert g["start"]>=end and g["start"]==max(g["ready"],g["start"]-g["wait"])
        assert g["core"]-g["start"]==c["pre_ticks"] and g["end"]-g["done"]==c["post_ticks"]
        assert 0<c["free_ticks"]<=c["busy_ticks"] and 0<=g["overlap"]<=g["done"]-g["core"]<=c["busy_ticks"]+1
        lam=Fraction(c["busy_ticks"]-c["free_ticks"],c["busy_ticks"])
        cost=g["done"]-g["core"]-c["free_ticks"]
        assert abs(float(lam*g["overlap"]-cost))<=.500001
        assert 0<=g["live"]<=20_000
        active=sum(x["first"]<=g["end"]<=x["end"] for x in groups)
        assert g["slots"]==active<=depth
        max_slots=max(max_slots,active)
        end=g["end"]
        timeline.append((g["start"]-g["wait"],end))
        hbf.append((g["first"],g["ready"]))
        bill.update(route=c["front_ticks"],pre=c["pre_ticks"],post=c["post_ticks"],
                    base=c["free_ticks"],contention=cost,wait=g["wait"])
        slack+=g["overlap"]
    assert len(lat)==16 and max_slots==s["peak_slots"]
    assert sum(bill.values())==end==s["wall_ticks"]
    t=0
    for a,z in sorted(timeline):
        assert a==t and z>a
        t=z
    assert t==end
    # Every serialized HBM write must fall in either a score or a non-score interval.
    noncore=bill["route"]+bill["pre"]+bill["post"]+bill["wait"]
    dry=fees[0]["front_ticks"]+fees[-1]["pre_ticks"]+fees[-1]["post_ticks"]
    assert groups[-1]["start"]>=max(x["ready"] for x in groups)
    assert 0<=N*4096-slack<=noncore-dry
    assert bill["wait"]>=max(0,groups[0]["pages"]*4096-next(g["publish"]-g["front"] for g in groups if g["batch"]==1))
    bill.update(wall=end,wire=s["wire_any_ps"]*3,wire_sum=s["link_busy_ps"]*3,
                startup=hbf[0][0],overlap=slack)
    right=hbf[0][0]
    for i,(a,z) in enumerate(hbf):
        if a>right:
            # Assign only the time after routing to an actual slot/depth constraint.
            split=max(groups[i]["publish"],right)
            released=groups[i-depth]["end"] if i>=depth else 0
            slot_at=groups[i-k]["end"] if i>=k else 0
            unlock=max(split,released)
            slot_free=max(split,slot_at)
            gated=groups[i-groups[i]["group"]-1]["end"] if gate and groups[i]["batch"] and groups[i]["group"]>=gate else 0
            available=max(unlock,gated)
            assert split<=slot_free<=unlock<=available<=a
            bill.update(front_gap=split-right,slot=slot_free-split,lead=unlock-slot_free,gate=available-unlock,issue=a-available)
        bill["active"]+=max(0,z-max(right,a))
        right=max(right,z)
    bill.update(drain=end-right,within=bill["active"]-bill["wire"],control=bill["pre"]+bill["post"])
    assert bill["within"]>=0
    assert end==sum(bill[v] for v in ("startup","front_gap","slot","lead","gate","issue","drain","within","wire"))
    return bill,lat


def summary(bill,lat):
    n=len(lat)
    wall=bill["wall"]
    qps=n*64*TPS/wall
    v=dict(qps=qps,useful_GBs=qps*USE/1024/1e9,wire_GBs=qps*N*4/1e9,mean_ms=sum(lat)*1000/(n*TPS),
           p99_ms=max(lat)*1000/TPS,any_pct=100*bill["wire"]/wall,channel_pct=100*bill["wire_sum"]/(16*wall),
           active_GBs=n*N*4096/16*TPS/(bill["wire"]*1e9))
    assert abs(v["wire_GBs"]-v["active_GBs"]*v["any_pct"]/100)<1e-8
    assert abs(v["channel_pct"]*16*1e3*4096/21334/100-v["wire_GBs"])<1e-8
    for metric in ("route","control","pre","post","base","wait","contention","overlap","startup",
                   "front_gap","slot","lead","gate","issue","drain","within"):
        v[metric+"_us"]=bill[metric]*1e6/(n*TPS)
    v["cycle_us"]=wall*1e6/(n*TPS)
    return v


if __name__=="__main__":
    assert __debug__
    from pathlib import Path
    counts=keys_and_pages()
    total=Counter()
    response=[]
    for r in (0,1):
        external=Path(load(BASE/"config.json")["external"])/f"r{r}"
        g=ints(BASE/f"r{r}/groups.csv")
        fees=[v for v in ints(BASE/"fees.csv") if v["rep"]==r]
        s=load(BASE/f"r{r}/stats.json")
        ack_checks(external/"ack.u32",g)
        bells_checked(external/"bells.csv",g,fees,2,s)
        bill,lat=clock(g,fees,layout(counts,2),2,2,s,check_layout=False)
        total.update(bill)
        response.extend(lat)
    print("PASS cross-check E053 fit320 using variable-group verifier",summary(total,response))
