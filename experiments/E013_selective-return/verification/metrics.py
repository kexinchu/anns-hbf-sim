"""Recalculate all E013 service cells from audited canonical observations."""
import csv
import json
from pathlib import Path
import numpy as np
E=Path("experiments/E013_selective-return")
V=E/"verification"
D=dict(np.load(V/"verified.npz"))
NAMES=["full","single","mask0","mask10","mask20"]
QD=[512,4096,20000]
with (E/"analysis/service.csv").open() as f:
    service={(r["mode"],int(r["qd"]),r["arm"]):r for r in csv.DictReader(f)}
with (E/"analysis/components.csv").open() as f:
    components={r["arm"]:r for r in csv.DictReader(f)}
assert len(service)==45 and len(components)==5
from_analysis=dict(np.load(E/"analysis/stages.npz"))
arrival=D["route_ms"]+D["map_ms"]+D["sq_ms"]
complete=D["score_ms"]+D["cq_ms"]
measured=np.sort(np.dstack([D[f"write{i}_ms"] for i in range(3)]),axis=2)[:,:,1]
wire=D["chunks"]*1024
logical=D["distinct_ids"]*1024
media=D["wait"]
w=np.random.default_rng(11011).multinomial(256,np.full(256,1/256),5000)
def reps(v):
    return ((w@(v[:256]+v[256:]))/512)
def interval(x):
    return np.quantile(x,[.025,.975])
def verify(actual,r):
    assert set(actual)==set(r)
    for k,val in actual.items():
        if isinstance(val,str):
            assert val==r[k]
        else:
            assert np.isclose(val,float(r[k]),atol=1e-8,rtol=0),(k,val,r[k])
    return len([v for v in actual.values() if not isinstance(v,str)])

compared=0
for i,name in enumerate(NAMES):
    row=dict(arm=name,commands=D["commands"][:,i].mean(),peak_gib=D["peak_bytes"][:,i].max()/2**30,
             median_write_gbs=wire[:,i].sum()/measured[:,i].sum()/1e6,write_ms=measured[:,i].mean())
    for stage in ("route_ms","map_ms","sq_ms","cq_ms","score_ms","copy_ms"):
        row[stage]=D[stage][:,i].mean()
    compared+=verify(row,components[name])
for stage,matrix in dict(pre=arrival,post=complete,media=media,wire=wire,useful=logical,write=measured,
                         score=D["score_ms"],route=D["route_ms"],pages=D["pages"]).items():
    np.testing.assert_allclose(from_analysis[stage],matrix.swapaxes(0,1),rtol=0,atol=1e-9)
assert from_analysis["peak"]==D["peak_bytes"].max()
assert from_analysis["arms"].tolist()==NAMES and from_analysis["depths"].tolist()==QD
summaries=[]
for mode,category in (("direct",1),("no_landing",0),("bounce",1)):
    for j,q in enumerate(QD):
        removed=media[:,:,0,j]
        wait=media[:,:,category,j]
        bounced=D["copy_ms"] if mode=="bounce" else np.zeros_like(wait)
        cpu=D["route_ms"]+D["score_ms"]+D["map_ms"]
        other=D["sq_ms"]+D["cq_ms"]+bounced
        elapsed=cpu+other+wait
        extra=other+(wait-removed)
        mean=elapsed.mean(0)
        qps=2048000/elapsed.sum(0)
        x=reps(elapsed)
        cb=reps(extra)
        hist=(elapsed[:256]+elapsed[256:])/2
        for i,name in enumerate(NAMES):
            low,high=interval(x[:,0]/x[:,i])
            fast,slow=interval(x[:,1]/x[:,i])
            lo,hi=interval((cb[:,i]-cb[:,0]/.9)*1000)
            row=dict(mode=mode,qd=q,arm=name,capacity_gib=D["capacity"][i]*4096/2**30,
                     recall=D["hits"][:,i].sum()/20480,pages_q=D["pages"][:,i].sum()/2048,
                     return_mb_q=wire[:,i].sum()/2048e6,media_ms=removed[:,i].mean(),
                     receive_ms=wait[:,i].mean(),extra_ms=extra[:,i].mean(),
                     mean_ms=mean[i],p99_ms=np.quantile(elapsed[:,i],.99),qps=qps[i],
                     retention=qps[i]/qps[0],retention_lo=low,retention_hi=high,
                     speed_vs_single=qps[i]/qps[1],speed_lo=fast,speed_hi=slow,
                     busy_gbs=wire[:,i].sum()/wait[:,i].sum()/1e6,
                     e2e_gbs=wire[:,i].sum()/elapsed[:,i].sum()/1e6,
                     useful_gbs=logical[:,i].sum()/elapsed[:,i].sum()/1e6,
                     budget_charge_us=(extra[:,i].mean()-extra[:,0].mean()/.9)*1000,
                     charge_lo=lo,charge_hi=hi,new_margin_us=(mean[0]/.9-mean[i])*1000,
                     slower_batches=int(np.sum(hist[:,i]>hist[:,0])),
                     qps0=1024000/elapsed[:256,i].sum(),qps1=1024000/elapsed[256:,i].sum())
            compared+=verify(row,service[mode,q,name])
            if mode=="direct" and q==20000:
                print(name,"main", {k:float(round(row[k],5)) for k in ("retention","qps","return_mb_q","mean_ms","p99_ms","new_margin_us","speed_vs_single")})
        # Descriptive order strata. This is not a randomized holdout.
        prefirst=D["order"][:,2]<D["order"][:,1]
        summaries.append(dict(mode=mode,qd=q,qps=qps.tolist(),retention=(qps/qps[0]).tolist(),
            speed_mask0_vs_single=float(qps[2]/qps[1]),mask0_retention_ci=interval(x[:,0]/x[:,2]).tolist(),
            mask0_speed_ci=interval(x[:,1]/x[:,2]).tolist(),
            mask0_speed_by_pass=[z[:,1].sum()/z[:,2].sum() for z in np.array_split(elapsed,2)],
            mask0_speed_by_order=[elapsed[b,1].sum()/elapsed[b,2].sum() for b in [prefirst,~prefirst]],
            mask0_margin_us=(mean[0]/.9-mean[2])*1000,
            mask0_gap_to_full_us=(mean[2]-mean[0])*1000,
            mask0_save_us_vs_single=(mean[1]-mean[2])*1000,
            mask0_added_control_us=(other[:,2]-other[:,1]).mean()*1000,
            mask0_wait_gain_us=(wait[:,1]-wait[:,2]).mean()*1000,
            mask0_no_sink_gain_us=(removed[:,1]-removed[:,2]).mean()*1000,
            mask0_wire_saving=1-wire[:,2].sum()/wire[:,1].sum()))
out=dict(components_and_service_cells=compared,
         consistent_stage_keys=sorted(from_analysis.keys()),return_MB_per_query=(wire.mean(0)/4e6).tolist(),
         payload_per_query_MB=logical[:,2].mean()/4e6,mask0_sidecar_MB_q=D["pages"][:,2].mean()/1e6,
         mean_chunks_per_page=(wire.sum(0)/D["pages"].sum(0)/1024).tolist(),
         total_rows_hist=np.load(V/"references.npz")["hist"].sum(0).tolist(),
         results=summaries)
(V/"recomputed.json").write_text(json.dumps(out,indent=2)+"\n")
print("matched",compared,"numeric components and service cells, stages and paired intervals")
