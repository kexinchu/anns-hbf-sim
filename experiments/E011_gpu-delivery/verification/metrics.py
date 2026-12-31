"""T025. Independently aggregate raw GPU + model stages and the E009 budget."""
from recompute import ARMS, OLD, EXP, DEPTH, EQ, fetch
import csv
import numpy as np

D = fetch("paired-001",256)
A = EXP/"analysis"
def same(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-10)
def table(file,key):
    with (A/file).open() as f:
        lines = list(csv.DictReader(f))
    rows = {tuple(row[k] for k in key): {k:float(v) for k,v in row.items() if k not in key} for row in lines}
    assert len(rows)==len(lines)
    return rows
def check(row, values):
    assert row.keys()==values.keys(), row.keys() ^ values.keys()
    for k,v in values.items():
        same(row[k],v)

g = table("service.csv",["mode","qd","arm"])
cost = table("components.csv",["arm"])
assert len(g)==45 and len(cost)==5
sink_duration = np.sort(np.stack([D["write0_ms"],D["write1_ms"],D["write2_ms"]]),axis=0)[1]
wait = D["media_ms"]
payload = D["pages"]*4096
useful = D["distinct_ids"]*1024
stages = dict(np.load(A/"stages.npz"))
EQ(stages["arms"],ARMS)
EQ(stages["depths"],DEPTH)
for k,v in {"pre":D["sq_ms"]+D["map_ms"]+D["route_ms"],"post":D["score_ms"]+D["cq_ms"],
            "media":wait,"wire":payload,"useful":useful,"write":sink_duration,
            "score":D["score_ms"],"route":D["route_ms"],"pages":D["pages"],"peak":D["peak_bytes"].max()}.items():
    same(v,stages[k])
for i,name in enumerate(ARMS):
    check(cost[(name,)], dict(commands=D["commands"][i].mean(),peak_gib=D["peak_bytes"][i].max()/2**30,
        median_write_gbs=payload[i].sum()/(1e6*sink_duration[i].sum()),write_ms=sink_duration[i].mean(),
        **{k:D[k][i].mean() for k in ["map_ms","score_ms","route_ms","sq_ms","cq_ms","copy_ms"]}))

# Use the same author resampling draws to verify every CSV field, then independent draws.
counts = np.random.default_rng(11011).multinomial(256,np.ones(256)/256,size=5000)
# Matrix columns represent paired batch numbers. Include all replicates and arms.
def bootstrap(X):
    return (X[:,:256]+X[:,256:])@counts.T/512
rng = np.random.default_rng(25025)
idx = rng.integers(256,size=(5000,256))
def interval(v):
    avg = .5*(v[:256]+v[256:])
    return avg[idx].mean(axis=1)
def ci(v):
    return np.quantile(v,[.025,.975])
base = D["route_ms"]+D["map_ms"]+D["score_ms"]
ctrl = D["sq_ms"]+D["cq_ms"]
caps = [20673561,7500000,7875000,8250000,9000000]
for j,qd in enumerate(DEPTH):
    for mode in ["no_landing","direct","bounce"]:
        zero = wait[:,:,0,j]
        recv = wait[:,:,int(mode!="no_landing"),j]
        cost = ctrl+recv-zero
        if mode=="bounce":
            cost = cost+D["copy_ms"]
        total = base+zero+cost
        charge = 1000*(cost-cost[0]/.9)
        margin = 1000*(total[0]/.9-total)
        boot = bootstrap(total)
        charge95 = np.quantile(bootstrap(charge),[.025,.975],axis=1)
        grouped = total[:,:256]+total[:,256:]
        for i,name in enumerate(ARMS):
            v = total[i]
            ret_lo,ret_hi = ci(boot[0]/boot[i])
            speed_lo,speed_hi = ci(boot[1]/boot[i])
            row = dict(capacity_gib=caps[i]*4096/2**30,recall=D["hits"][i].sum()/(512*40),
                       pages_q=D["pages"][i].sum()/2048,return_mb_q=payload[i].sum()/2048/1e6,
                       media_ms=zero[i].mean(),receive_ms=recv[i].mean(),extra_ms=cost[i].mean(),
                       mean_ms=v.mean(),p99_ms=np.quantile(v,.99),qps=2048000/v.sum(),
                       retention=total[0].sum()/v.sum(),retention_lo=ret_lo,retention_hi=ret_hi,
                       speed_vs_single=total[1].sum()/v.sum(),speed_lo=speed_lo,speed_hi=speed_hi,
                       busy_gbs=payload[i].sum()/recv[i].sum()/1e6,e2e_gbs=payload[i].sum()/v.sum()/1e6,
                       useful_gbs=useful[i].sum()/v.sum()/1e6,budget_charge_us=charge[i].mean(),
                       charge_lo=charge95[0,i],charge_hi=charge95[1,i],new_margin_us=margin[i].mean(),
                       slower_batches=np.count_nonzero(grouped[i]>grouped[0]),qps0=1024000/v[:256].sum(),
                       qps1=1024000/v[256:].sum())
            check(g[(mode,str(qd),name)],row)
            if qd==20000 and mode=="direct":
                s1 = D["order"][0] < D["order"][i]
                masks = [np.arange(512)<256,np.arange(512)>=256,s1,~s1]
                sensitivity = [total[0,m].sum()/v[m].sum() for m in masks if m.any()]
                print(name,"ratio",row["retention"],"CI",ci(interval(total[0])/interval(v)),
                      "first second full-first other-first",np.round(sensitivity,6),
                      "slower",row["slower_batches"],"margin CI",ci(interval(margin[i])))
        if mode=="direct":
            if qd == 20000:
                for drop in [1,5]:
                    keep = np.argsort(grouped.max(axis=0))[:-drop]
                    print("drop", drop, "largest paired maxima, retention",
                          grouped[0,keep].sum()/grouped[:,keep].sum(axis=1))
                for k in ["map_ms","sq_ms","cq_ms","score_ms","copy_ms"]:
                    print(k, "median", np.median(D[k],axis=1), "max",D[k].max(axis=1))
            residual = (OLD["route_ms"]+OLD["old_ms"]+zero[0])/.9 - (
                         OLD["route_ms"]+OLD["issue_ms"]+OLD["indirect_ms"]+zero[1])
            changed = (D["map_ms"]+D["score_ms"])[:2]-np.stack([OLD["old_ms"],OLD["issue_ms"]+OLD["indirect_ms"]])
            movement = 1e3*(changed[1]-changed[0]/.9)
            same(1000*residual-charge[1]-movement,margin[1])
            print(qd,"old us",residual.mean()*1000,"weighted control and landing",
                  np.mean(ctrl[1]-ctrl[0]/.9)*1000,np.mean((recv-zero)[1]-(recv-zero)[0]/.9)*1000,
                  "charge",charge[1].mean(),"CI",ci(interval(charge[1])),"other movement",movement.mean(),
                  "new margin",margin[1].mean())
            print(qd,"FULL vs SINGLE difference us",1000*(total[1]-total[0]).mean(),
                  "single no shared route", (total[0]-D["route_ms"][0]).sum()/(total[1]-D["route_ms"][1]).sum())
        print(mode,qd,"qps",np.round(4000/total.mean(1),2),"P99",np.round(np.quantile(total,.99,axis=1),4))
print("All cells and stages checked")
