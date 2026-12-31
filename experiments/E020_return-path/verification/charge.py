"""Reconstruct all 96 tariffs directly from GPU-002 event intervals."""
from isolated import *
from thresholds import front
from statistics import median
from collections import defaultdict
RATIO=67/14.56128
def device_plane(ms,blocks):
    # Non-distance kernels use the grid-size occupancy correction of E018.
    gain=max(1.,RATIO*min(1.,blocks/132)/min(1.,blocks/24))
    return max(min(ms,.001),ms/gain)
def compare_dict(expected,observed,key):
    fields=list(expected)
    np.testing.assert_allclose([expected[k] for k in fields],[float(observed[k]) for k in fields],
                               atol=1.e-8,rtol=5.e-11,err_msg=str(key))
def charges(raw=None):
    data=rows(E/"results/gpu-002/raw/cost.csv")
    batches,trace,_=inputs()
    rates=defaultdict(list)
    shapes=defaultdict(list)
    for x in data:
        case=(int(x["i"]),int(x["shards"]))
        for k,v in x.items():
            if k.endswith("_ms"):
                rates[*case,k].append(float(v))
                rates[case[0],0,k].append(float(v))
    bills={}
    for r in batches:
        i=r["i"]
        for shard in (32,128,512):
            def sample(name,s=shard):
                samples=rates[i,s,name+"_ms"]
                assert len(samples)==(3 if s else 9)
                return median(samples)
            mask=sample("zero_mask",0)/RATIO+device_plane(sample("mask",0),r["lists"])
            owner=sample("zero_owner",0)/RATIO+device_plane(sample("owners",0),r["lists"])
            owner+=device_plane(sample("emit",0),(r["n"]+255)//256)
            bill=dict(mask_ms=mask,owner_ms=owner,reset_ms=sample("reset")/RATIO,
                      fence_ms=sample("fence"),merge_ms=device_plane(sample("merge"),64),
                      hot_ms=sample("hot")/RATIO,cold_mb=max(sample("cold")*256.032,r["distinct"]*.001024),
                      source_cold_ms=sample("cold"),source_hot_ms=sample("hot"))
            shapes[shard].append(bill)
            bills[i,shard]=bill
    summary={}
    for s,v in shapes.items():
        x={k:float(np.mean([item[k] for item in v])) for k in v[0]}
        x["score_reset_tail_ms"]=sum(x[k] for k in ("hot_ms","reset_ms","merge_ms","fence_ms"))
        summary[s]=x
    choice=min(summary,key=lambda key:summary[key]["score_reset_tail_ms"])
    if raw is not None:
        records=rows(raw/"gpu_fit.csv")
        costs=rows(raw/"tariffs.csv")
        assert {(int(r["i"]),int(r["shards"])) for r in records}==set(bills) and len(records)==96
        assert {int(r["shards"]) for r in costs}==set(summary) and len(costs)==3
        for z in costs:
            key=int(z["shards"])
            compare_dict(summary[key],z,key)
        for z in records:
            key=int(z["i"]),int(z["shards"])
            compare_dict(bills[key],z,key)
    devices=front()
    ids=np.array([r["i"] for r in batches])
    projected=np.load(S/"raw/projections.npz")["geometric"]
    assert np.allclose(projected[ids,6]+projected[ids,5],projected[ids,:3].sum(1))
    print("PASS",len(bills),"tariffs. Shards",choice,"hot ms",summary[choice]["hot_ms"],flush=True)
    return dict((i,bills[i,choice]) for i in ids),choice,projected,{i:(dv,projected[i,6]-dv) for i,(_,dv) in zip(ids,devices)}
if __name__=="__main__":charges(E/"results"/sys.argv[1]/"raw" if len(sys.argv)>1 else None)
