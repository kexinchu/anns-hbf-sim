"""Post-hoc T029 robustness checks. Attribution and counterfactuals, not new measurements."""
from pathlib import Path
import json
import hashlib
import numpy as np
v=Path("experiments/E013_selective-return/verification")
prev=Path("experiments/E011_gpu-delivery/results/paired-001")
p=prev/"raw/batches.npz"
r=json.loads((prev/"run.json").read_text())
assert r["status"]=="completed" and r["raw_sha256"][str(p)]==hashlib.sha256(p.read_bytes()).hexdigest()
z=dict(np.load(p))
d=dict(np.load(v/"verified.npz"))
idx=np.argsort(z["data"][:,0]*5+z["data"][:,3])
prior={k:x[idx].reshape(-1,5) for k,x in zip(z["columns"],z["data"].T)}
assert z["arms"].tolist()[:2]==["full","single"]
prior["wait"]=z["media_ms"][idx].reshape(512,5,2,3)
for key in ("trace_index","arm","hits","query_offset","route_ms","pages","commands","distinct_ids"):
    np.testing.assert_array_equal(d[key][:,:2],prior[key][:,:2])
np.testing.assert_array_equal(z["ids"][idx].reshape(512,5,4,10)[:,:2],np.load("build/tier30/spann/staged/p35.npz")["answers"].reshape(512,4,10)[:,None].repeat(2,axis=1))
np.testing.assert_allclose(prior["wait"][:,:2,0],d["wait"][:,:2,0],rtol=0,atol=1e-9)

stages=["route_ms","map_ms","sq_ms","cq_ms","score_ms"]
def direct(x):
    return sum(x[k] for k in stages)+x["wait"][:,:,1,-1]
t=direct(d)
old=direct(prior)
def profile(x):
    return dict(qps=(4000/x.mean(0)).tolist(),p99_ms=np.quantile(x,.99,axis=0).tolist(),
                ratio_full_to_mask0=x[:,0].mean()/x[:,2].mean(),
                p99_delta_mask0_minus_full=np.quantile(x[:,2],.99)-np.quantile(x[:,0],.99),
                n=len(x))
groups={}
for i,k in enumerate(("pass1","pass2")):
    groups[k]=profile(t[i*256:(i+1)*256])
for k,c in [("mask_before_full",d["order"][:,2]<d["order"][:,0]),("full_before_mask",d["order"][:,2]>d["order"][:,0])]:
    groups[k]=profile(t[c])
for arm in range(5):
    groups[f"full_at_rank{arm}"]=profile(t[d["order"][:,0]==arm])
    groups[f"mask_at_rank{arm}"]=profile(t[d["order"][:,2]==arm])
for i,cut in enumerate(np.array_split(np.argsort(d["epoch"][:,0]),4)):
    groups[f"chronological_quarter_{i+1}"]=profile(t[cut])
for quant in (.95,.99):
    keep=t[:,:3].max(axis=1)<=np.quantile(t[:,:3].max(axis=1),quant)
    groups[f"paired_trim_above_{quant}"]=profile(t[keep])

def bounds(a):
    return np.quantile(a,[.025,.5,.975],axis=0).tolist()
rng=np.random.default_rng(132029)
diff=[]
distribution=[]
for _ in range(20):
    i=rng.integers(0,256,(250,256))
    x=t[np.column_stack([i,i+256]),:3]
    q=np.quantile(x,.99,axis=1)
    diff.append(np.column_stack([q[:,2]-q[:,0],q[:,2]-q[:,1]]))
    distribution.append(q)
diff=np.concatenate(diff)
# Shared fixture, same group repeated in both passes. Sample the entire original group as a unit.
order=np.argsort(d["epoch"][:256,0])
# Within each group each repeat permutes its batches independently.
clusters=np.array_split(order,52)
values=[]
for _ in range(5000):
    g=rng.integers(0,52,size=52)
    points=np.concatenate([clusters[j] for j in g])
    y=t[np.r_[points,points+256]]
    values.append([y[:,0].mean()/y[:,2].mean(),y[:,1].mean()/y[:,2].mean(),
                   np.quantile(y[:,2],.99)-np.quantile(y[:,0],.99)])
gaps={k:((d[k][:,:2]-prior[k][:,:2]).mean(0)*1000).tolist() for k in stages}
gaps["wait_us"]=((d["wait"][:,:2,1,-1]-prior["wait"][:,:2,1,-1]).mean(0)*1000).tolist()
# Sensitivity only. The original H015 claim is a within-run comparison.
without_score_gain=t[:,2]+d["score_ms"][:,0]-d["score_ms"][:,2]
transplant=old[:,1]+t[:,2]-t[:,1]
without_single_score_gain=transplant+d["score_ms"][:,1]-d["score_ms"][:,2]
relative=old[:,0].mean()/t[:,2].mean()
answer=dict(order_subsets=groups,
            p99_ms_intervals_full_single_mask0=bounds(np.concatenate(distribution)),
            paired_p99_ms_difference_CI_vs_full_and_single=bounds(diff),
            paired_group_CI_retention_speed_and_p99_difference=bounds(values),
            median_of_paired_ms_differences_mask_full=np.median(t[:,2]-t[:,0]),
            matched_baselines_qps_E011=(4000/old[:,:2].mean(0)).tolist(),
            matched_baselines_qps_E013=(4000/t[:,:2].mean(0)).tolist(),
            delta_E013_minus_E011_us_full_single=((t[:,:2]-old[:,:2]).mean(0)*1000).tolist(),
            stage_deltas_us_full_single=gaps,
            same_full_score_retention=t[:,0].mean()/without_score_gain.mean(),
            same_full_score_margin_us=(t[:,0]-without_score_gain).mean()*1000,
            compare_E013_mask0_to_E011_full_ratio=relative,
            ratio_E011_full_to_E011_single_plus_E013_mask_savings=old[:,0].mean()/transplant.mean(),
            ratio_if_no_mask_score_advantage_over_single=old[:,0].mean()/without_single_score_gain.mean())
(v/"robustness.json").write_text(json.dumps(answer,indent=2)+"\n")
for k,x in answer.items():
    if k!="order_subsets":print(k,x)
for k,x in groups.items():
    print(k,round(x["ratio_full_to_mask0"],5),round(x["p99_delta_mask0_minus_full"],4),x["n"])
