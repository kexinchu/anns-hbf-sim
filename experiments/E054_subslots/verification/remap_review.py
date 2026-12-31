"""T197. Verify a GPU address-only probe, distinct from the 4 GiB scored runs."""
import hashlib
import numpy as np
from reference import E,ROOT,POOL,N,read,source,pinned,sha,ints,load


def check(run):
    m=pinned(run)
    assert m["environment"]["resource"]=="gpu"
    samples=read(run/"raw/checks.csv")
    events=read(run/"raw/events.csv")
    assert len(samples)==4
    assert {(v["case"],int(v["rep"])) for v in samples}=={(v,r) for v in ("k4l3","k8l2") for r in range(2)}
    n=0
    for row in samples:
        case=row["case"]
        r=int(row["rep"])
        orig=E/"results/lead-001/raw"/case
        spec=load(source(orig/"config.json"))
        k,m=spec["slots"],spec["lead"]
        grain=POOL//k
        groups=ints(source(orig/f"r{r}/groups.csv"))
        assert int(row["pool_bytes"])==m*grain*4096 and int(row["pages"])==N
        assert int(row["allocated_bytes"])<7*2**30
        path=ROOT/f"build/e054-subslots/gpu-001/k{k}/commands{r}.bin"
        assert sha(path)==row["input_sha"]
        sq=np.memmap(path,"<u4","r").reshape(-1,4)
        h=hashlib.sha256()
        schedule=[]
        for i,g in enumerate(groups):
            src=(i%k)*grain
            target=(i%m)*grain
            a=g["offset"]
            span=g["pages"]
            assert g["dest"]==src and g["epoch"]==i+1
            assert target+span<=m*grain
            if i>=m:assert groups[i-m]["end"]<=g["first"]
            v=sq[a:a+span].copy()
            assert np.all(v[:,3]==i+1) and np.array_equal(v[:,1],src+np.arange(span))
            v[:,1]=target+np.arange(span)
            h.update(v)
            schedule.extend([(g["first"],1,i+1,src,target,span),(g["end"],-1,i+1,src,target,span)])
        assert row["mapped_sha"]==h.hexdigest()
        recorded=[v for v in events if v["case"]==case and int(v["rep"])==r]
        n+=len(recorded)
        live={}
        peak=0
        for q,p in zip(sorted(schedule),recorded,strict=True):
            tick,op,epoch,src,dst,span=q
            if op==1:
                assert dst not in live
                live[dst]=epoch
            else:assert live.pop(dst)==epoch
            peak=max(peak,len(live))
            assert [int(p[c]) for c in ("tick","epoch","release","src","dest","pages","occupied")]==[tick,epoch,int(op==-1),src,dst,span,len(live)]
        assert not live and peak==m==int(row["peak_slots"])
        print(case,r,"probe GiB",int(row["pool_bytes"])/2**30,"peak groups",peak,"hash",h.hexdigest())
    assert n==len(events)
    print("PASS",n,"lifetime events and",4*N,"translated page destinations, address-only probe")


if __name__=="__main__":
    assert __debug__
    check(E/"results/remap-001")
