"""Independent CPU recomputation for E007 with frozen unfused feature arithmetic."""
import csv
import hashlib
import heapq
import json
from pathlib import Path
import sys

import numpy as np


def replay_sample(ordered_lists, offsets, qd):
    """Separate heap simulation of cold-page read service in 1/3 ns ticks."""
    pages = iter(p for h in ordered_lists for p in range(offsets[h],offsets[h+1]))
    units = [0]*20000
    link = [0]*16
    queue = []

    def send(t):
        p=next(pages,None)
        if p is not None:
            u=p%20000
            units[u]=max(t,units[u])+60000
            heapq.heappush(queue,(units[u],p%16))

    for _ in range(qd):
        send(0)
    now=0
    while queue:
        now,c=heapq.heappop(queue)
        if c==16:
            send(now)
        else:
            link[c]=max(now,link[c])+64
            heapq.heappush(queue,(link[c],16))
    return now/3000000


def predict(scores, pages, mask, frozen):
    """Unfold the original 17 features and maximize predicted gain net of page cost."""
    position=np.arange(1,65)
    logpos=np.log(position)
    pages_log=np.log1p(pages)
    d=scores.astype(float)
    a,b,c=d[:,:,:1], d[:,:,7:8], d[:,:,31:32]
    relative=(d-a)/np.maximum(d,1e-5)
    x=np.stack(np.broadcast_arrays(logpos,logpos**2,position,pages_log,d,d-a,relative,
                                   a,b,c,b-a,c-b,a*logpos,b*logpos,c*logpos,
                                   pages_log*logpos,relative*logpos),axis=-1)
    model=frozen["model"]
    w=np.asarray(model["weights"])
    prediction=np.exp((x-model["center"])/model["scale"]@w[1:]+w[0])
    price,=[v["value"] for v in frozen["settings"]
            if v["policy"]=="price" and v["target"]==0.953]
    utility=(prediction*mask).cumsum(-1)-price*(pages*mask).cumsum(-1)
    opt=np.argmax(np.pad(utility,((0,0),(0,0),(1,0))),axis=-1)
    return mask & (position<=opt[:,:,None])


def exact(raw_image, head_vectors, query, selected, head_rank, directory):
    dtype=np.dtype([("id","<u4"),("x","<f2",512)])
    known=head_rank[:10]
    ids=[directory["heads"][known]]
    dist=[np.square(head_vectors[known].astype("f2").astype(float)-query).sum(1)]
    with raw_image.open("rb") as fd:
        for h in selected:
            fd.seek(int(directory["offsets"][h])*4096)
            rows=np.fromfile(fd,dtype=dtype,count=int(directory["counts"][h]))
            ids.append(rows["id"])
            dist.append(np.square(rows["x"].astype(float)-query).sum(1))
    unique,idx=np.unique(np.concatenate(ids),return_index=True)
    score=np.concatenate(dist)[idx]
    return unique[np.lexsort((unique,score))[:10]]


exp=Path("experiments/E007_tuned-online")
run=exp/"results"/(sys.argv[1] if len(sys.argv)>1 else "tuned-001")
meta=json.loads((run/"run.json").read_text())
assert meta["status"]=="completed" and meta["exit_code"]==0
for manifest in [meta["raw_sha256"],meta["source_versions"]["sha256"],meta["dataset"]["sha256"]]:
    for path,digest in manifest.items():
        with open(path,"rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==digest,path
    print("matching hashes",len(manifest))
image=meta["dataset"]["page_image"]
assert Path(image["path"]).stat().st_mtime_ns==image["mtime_ns"]
assert Path(image["path"]).stat().st_size==image["bytes"]
raw=dict(np.load(run/"raw/batches.npz"))
arms=raw["arms"].tolist()
assert arms==["prefix40","prefix44","adaptive","direct40","direct44"]
d=dict(zip(raw["columns"],raw["data"].T))
reps=int(max(d["repeat"]))+1
n=len(raw["ids"])*4//len(arms)//reps
if run.name=="tuned-001":
    assert (n,reps)==(1024,2)
assert d["peak_bytes"].max()<=7*(1<<30)
assert (d["publish_ms"]>=d["selection_ms"]).all()
assert min(d["hbf_ms"])>=0 and min(d["score_ms"])>0
queries=np.load("build/laion-ivf/graph-v1/query.npy")[:n]
calibration=np.load("build/laion-ivf/data/query.npy")[128:384]
assert not ({q.tobytes() for q in queries} & {q.tobytes() for q in calibration})
truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:256+n]
log=json.loads((run/"raw/stdout.log").read_text().splitlines()[0])
assert hashlib.sha256(queries.tobytes()).hexdigest()==log["query_sha"]
assert hashlib.sha256(truth.tobytes()).hexdigest()==log["truth_sha"]
root=Path("build/tier30/spann")
directory=dict(np.load(root/"directory.npz"))
offsets=directory["offsets"]
page_cost=np.diff(offsets).astype("i8")
assert np.array_equal(page_cost,(directory["counts"].astype("i8")*1028+4095)//4096)
head_vectors=np.memmap(root/"index/SPTAGHeadVectors.bin","<f4","r",offset=8).reshape(-1,512)
owners=dict(np.load(root/"validation/gt_final.npz"))
at=np.searchsorted(owners["ids"],truth)
assert (owners["ids"][at]==truth).all()
owner=owners["heads"][at]
resident=owners["ids_that_are_heads"][at]
policy=Path("experiments/E002_adaptive-postings/results/prefix-001/raw/frozen.json")
frozen=json.loads(policy.read_text())["64"]
order=np.lexsort((d["query_offset"],d["repeat"],d["arm"]))
rows=order.reshape(len(arms),-1)
lo=d["query_offset"][rows].astype(int)
assert (lo==np.tile(np.arange(0,n,4),reps)[None,:]).all()
assert np.array_equal(d["arm"][rows],np.broadcast_to(np.arange(5)[:,None],rows.shape))
assert np.array_equal(d["repeat"][rows],np.broadcast_to(np.repeat(np.arange(reps),n//4),rows.shape))
for k in ("heads","distances"):
    assert (raw[k][rows[:3]]==raw[k][rows[0]]).all()
assert (d["route_ms"][rows[:3]]==d["route_ms"][rows[0]]).all()
if reps==2:
    for key,chosen in [("arm_order",rows[:3]),("route_order",rows[[0,3,4]])]:
        seq=d[key][chosen]
        assert (np.sort(seq,axis=0)==np.arange(3)[:,None]).all()
        assert (seq.reshape(3,2,-1).sum(axis=1)==2).all()
assert (np.diff(np.sort(raw["ids"],axis=2),axis=2)>0).all()
times=d["route_ms"]+d["publish_ms"]+d["score_ms"]+d["hbf_ms"]
output_ids=raw["ids"]
assert ((output_ids>=0)&(output_ids<30000000)).all()
samples={}
source6=Path("experiments/E006_tuned-pruning/results/grid-001/raw")
manifest6=json.loads((source6/"manifest.json").read_text())
for f in ("build/tier30/spann/validation/gt_final.npz","build/laion-ivf/data/query.npy"):
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==manifest6[f]["sha256"]
comparators=json.loads((source6/"comparators.json").read_text())
cfg=json.loads((exp/"configs/paired.json").read_text())
assert cfg["ratios"]=={"40":1.418,"44":1.405}
grid=dict(np.load(source6/"heldout.npz"))
archive=dict(np.load(source6/"points.npz"))
for label,depth,minhits in [("envelope",40,19456),("matched_envelope",44,19500)]:
    p=comparators[label]
    assert p["depth"]==depth and cfg["ratios"][str(depth)]==p["ratio"]
    loc=np.where(grid["hits"]>=minhits)
    assert grid["pages"][loc].min()==p["pages"]
    at=int(np.argwhere(grid["ratios"]==p["ratio"]).item()), depth-1
    assert grid["hits"][at]==p["hits"] and grid["pages"][at]==p["pages"]
print("Both E006 heldout minima and E007 settings matched")
for arm,which in zip(arms,rows):
    route=raw["heads"][which]
    score=raw["distances"][which]
    valid=(route>=0)&(page_cost[route]>0)
    if arm=="adaptive":
        cutoff=score[:,:,:1]*1.8
        valid &= (score<=cutoff)|(cutoff<=.1)
        expected=predict(score,page_cost[route],valid,frozen)
    else:
        # Use the literal SPTAG cutoff product and an explicit "break" in rank order.
        width=int(arm[-2:])
        threshold={40:1.418,44:1.405}[width]
        expected=np.zeros_like(valid)
        for batch in range(len(which)):
            for lane in range(4):
                cap=float(score[batch,lane,0]*np.float32(threshold))
                for pos in range(width):
                    if cap>0.1 and float(score[batch,lane,pos])>cap:
                        break
                    expected[batch,lane,pos]=valid[batch,lane,pos]

    assert np.array_equal(expected,raw["active"][which]),arm
    width=64 if arm in arms[:3] else int(arm[-2:])
    assert (np.diff(score[:,:,:width],axis=-1)>=0).all()
    assert (route[:,:,:width]>=0).all() and (route[:,:,width:]==-1).all()
    if arm in ("prefix40","direct40","direct44"):
        err=0.
        for j,r in enumerate(which):
            base=int(d["query_offset"][r])
            coords=head_vectors[route[j,:,:width]].astype("f2").astype(float)
            reference=np.square(coords-queries[base:base+4,None,:]).sum(-1)
            delta=np.max(np.abs(score[j,:,:width]-reference))
            err=max(err,delta)
        print("FP64 sorted head L2 max absolute error",arm,err)
        assert err<1e-5
    for j,r in enumerate(which):
        base=int(d["query_offset"][r])
        rank=route[j]
        lists=rank[expected[j]]
        unique=np.unique(lists)
        assert len(lists)==d["lists"][r]
        assert page_cost[unique].sum()==d["pages"][r]
        assert directory["counts"][lists].sum()==d["records"][r]
        total=0
        for lane in range(4):
            pos=base+lane
            selected=rank[lane][expected[j,lane]]
            available=directory["heads"][rank[lane,:10]]
            visible=np.isin(truth[pos],available)
            visible |= np.isin(owner[pos],selected).any(1)&~resident[pos]
            actual=set(truth[pos]) & set(output_ids[r,lane])
            assert actual==set(truth[pos,visible])
            total+=len(actual)
        assert total==d["hits"][r]
        if j in (39,303,455):
            samples[r]={qd: replay_sample(unique,offsets,qd) for qd in (64,256,512,4096,20000)}
            assert abs(d["hbf_ms"][r]-samples[r][20000])<1e-8
            lane=j%4
            selected=rank[lane][expected[j,lane]]
            reference=exact(Path(image["path"]),head_vectors,queries[base+lane],selected,
                            rank[lane],directory)
            np.testing.assert_array_equal(reference,output_ids[r,lane])
    t=times[which]
    print(arm,"hits",d["hits"][which].sum(),"recall",d["hits"][which].mean()/40,
          "pages",d["pages"][which].mean()/4,"QPS",round(4000/t.mean(),3),
          "mean",round(t.mean(),6),"P99",round(np.quantile(t,.99),6),
          "extra reads",d["extra_reads"][which].sum())
    print("route/select/publish/hbf/score us",*[round(1000*d[k][which].mean(),3)
          for k in ("route_ms","selection_ms","publish_ms","hbf_ms","score_ms")])
    if reps==2:
        print("pass qps",4000/t.reshape(2,-1).mean(1),
              "recalls",d["hits"][which].reshape(2,-1).mean(1)/40,
              "changed answers",np.any(output_ids[which[:256]]!=output_ids[which[256:]],axis=-1).sum())
print("peak GiB",d["peak_bytes"].max()/2**30)
if reps==2:
    draws=np.random.default_rng(1776).integers(256,size=(5000,256))
    def bootstrap(metric,idx):
        return metric[idx].reshape(2,-1).sum(0)[draws].sum(1)
    def quantiles(a):
        return np.quantile(a,[.025,.975])
    def ratio(x,y):
        return times[x].sum()/times[y].sum()
    ad=rows[2]
    for key,ref in zip(arms,rows):
        if key=="adaptive":
            continue
        ordering="arm_order" if key.startswith("prefix") else "route_order"
        first=d[ordering][ad]<d[ordering][ref]
        print(key,"adaptive ratio",ratio(ref,ad),"CI",
              quantiles(bootstrap(times,ref)/bootstrap(times,ad)),
              "adaptive first",ratio(ref[first],ad[first]),"baseline first",ratio(ref[~first],ad[~first]))
        print("savings",1-d["pages"][ad].sum()/d["pages"][ref].sum(),"CI",
              quantiles(1-bootstrap(d["pages"],ad)/bootstrap(d["pages"],ref)))
    print("absolute recall CI",quantiles(bootstrap(d["hits"],ad)/20480))
    print("paired recall delta CI",quantiles((bootstrap(d["hits"],ad)-bootstrap(d["hits"],rows[0]))/20480))
    def tail(metric):
        return np.quantile(metric.reshape(2,-1)[:,draws],.99,axis=(0,2))
    print("paired P99 delta CI (ms)",quantiles(tail(times[ad])-tail(times[rows[0]])))
    for rep in (0,1):
        subset=d["repeat"][ad]==rep
        print("pass",rep,"adaptive / prefix40 QPS",ratio(rows[0][subset],ad[subset]),
              "P99 change (ms)",np.quantile(times[ad[subset]],.99)-np.quantile(times[rows[0][subset]],.99))
        groups=d["group"][ad]
        group_ratios=[]
        for g in np.unique(groups[subset]):
            mask=subset&(groups==g)
            assert mask.sum()==(10 if g<25 else 6)
            group_ratios.append(ratio(rows[0][mask],ad[mask]))
        print("pass",rep,"group gain >0, >=5% counts",np.sum(np.array(group_ratios)>1),
              np.sum(np.array(group_ratios)>=1.05))
    print("batches hurt by adaptive",np.sum(times[ad].reshape(2,-1).sum(0)>times[rows[0]].reshape(2,-1).sum(0)))
    print("primary budget deficit at +5% (us)",1000*(times[ad].mean()-times[rows[0]].mean()/1.05))
    kept=np.argsort(times[rows[0]]+times[ad])[:-10]
    print("primary comparison slowest 10 batches removed within matched pairs, by pooled latency",
          ratio(rows[0][kept],ad[kept]))
    print("primary batches with extra pages",np.sum(d["pages"][ad].reshape(2,-1).sum(0)>d["pages"][rows[0]].reshape(2,-1).sum(0)))
    print("direct40 != prefix40",np.any(output_ids[rows[0]]!=output_ids[rows[3]],axis=-1).sum())
    print("direct44 != prefix44",np.any(output_ids[rows[1]]!=output_ids[rows[4]],axis=-1).sum())
    folder=exp/"analysis"
    if run.name=="tuned-001":
        assert all((folder/p).is_file() for p in ("performance.csv","effects.csv","hardware.csv","hardware-samples.npz"))
        effects={r["base"]:r for r in csv.DictReader((folder/"effects.csv").open())}
        for idx in (0,1,3,4):
            ref=rows[idx]
            e=effects[arms[idx]]
            assert abs(float(e["throughput_ratio"])-ratio(ref,ad))<1e-8
            assert abs(float(e["page_saving"])-(1-d["pages"][ad].sum()/d["pages"][ref].sum()))<1e-8
            assert int(e["batches_slower"])==np.sum(times[ad].reshape(2,-1).sum(0)>times[ref].reshape(2,-1).sum(0))
        print("effects.csv point estimates matched")
    if (folder/"performance.csv").exists():
        report={e["path"]:e for e in csv.DictReader((folder/"performance.csv").open())}
        for arm,which in zip(arms,rows):
            metrics=dict(qps=4000/times[which].mean(),mean_ms=times[which].mean(),
                         p99_ms=np.quantile(times[which],.99),recall=d["hits"][which].mean()/40,
                         pages_q=d["pages"][which].mean()/4)
            assert all(abs(float(report[arm][k])-v)<1e-8 for k,v in metrics.items())
        print("performance.csv matched")

    if (folder/"hardware.csv").exists() and (folder/"hardware-samples.npz").exists():
        raw_qd=np.load(folder/"hardware-samples.npz")
        depths=raw_qd["depths"]
        waits=raw_qd["wait"]
        assert list(depths)==[64,256,512,4096,20000]
        assert np.all(np.abs(waits[:,-1]-d["hbf_ms"])<1e-9)
        for r,expected in samples.items():
            assert all(abs(waits[r,j]-expected[q])<1e-9 for j,q in enumerate(depths))
        report={(e["path"],int(e["qd"])):e for e in csv.DictReader((folder/"hardware.csv").open())}
        assert len(report)==25
        for arm,which in zip(arms,rows):
            for i,depth in enumerate(depths):
                medium=waits[which,i]
                t=times[which]-d["hbf_ms"][which]+medium
                metrics=dict(wait_ms=medium.mean(),conditional_qps=4000/t.mean(),mean_ms=t.mean(),
                             p99_ms=np.quantile(t,.99))
                assert all(abs(float(report[arm,depth][k])-v)<1e-8 for k,v in metrics.items())
        print("hardware.csv matched, Python heap samples",len(samples)*len(depths))

    for i,q in enumerate(depths):
        t=times-d["hbf_ms"]+waits[:,i]
        print("conditional QD",q,"gain vs prefix40",t[rows[0]].mean()/t[ad].mean()-1,
            "paired CI",quantiles(bootstrap(t,rows[0])/bootstrap(t,ad))-1)
    changes=np.argwhere(np.any(output_ids[rows[1]]!=output_ids[rows[4]],axis=-1))
    for j,lane in changes:
        for tag in (1,4):
            r=rows[tag,j]
            rank=raw["heads"][r,lane]
            selected=rank[raw["active"][r,lane]]
            qid=int(d["query_offset"][r])+lane
            ref=exact(Path(image["path"]),head_vectors,queries[qid],selected,rank,directory)
            np.testing.assert_array_equal(ref,output_ids[r,lane])
            print(arms[tag],qid,"pass",int(d["repeat"][r]),"lists",len(selected),"hits",
                  len(set(ref)&set(truth[qid])))
# The original comparisons used the same ordering by repeat and query batch.
for i,label in enumerate(["envelope","matched_envelope","learned"]):
    print(label,"vs E006 changed hits (batches)",np.sum(
          d["hits"][rows[i]]!=archive[label+"_hits"].reshape(-1,4).sum(1)),
          "changed pages (batches)",np.sum(d["pages"][rows[i]]!=archive[label+"_pages"]),
          "mean change pages/q",(d["pages"][rows[i]]-archive[label+"_pages"]).mean()/4)
old=dict(np.load("experiments/E005_online-budget/results/online-001/raw/batches.npz"))
columns=dict(zip(old["columns"],old["data"].T))
inds=np.lexsort((columns["query_offset"],columns["repeat"],columns["arm"])).reshape(5,-1)[2]
print("adaptive vs E005 changed answers",np.sum(
      np.any(output_ids[ad]!=old["ids"][inds],axis=-1)))
print("adaptive vs E005 changed masks",np.sum(
      np.any(raw["active"][ad]!=old["active"][inds],axis=-1)))
print("adaptive vs E005 changed heads",np.sum(
      np.any(raw["heads"][ad]!=old["heads"][inds],axis=-1)))
for i in [0,1,3,4]:
    ref=rows[i]
    valid=(d["extra_reads"][ad]+d["extra_reads"][ref])==0
    print("excl. refill",arms[i],valid.sum(),ratio(ref[valid],ad[valid]))
    print("paired P99 delta CI vs",arms[i],quantiles(tail(times[ad])-tail(times[ref])))
    print("adaptive minus",arms[i],"mean us, publish/hbf/score",*[round(1000*(d[k][ad]-d[k][ref]).mean(),2)
      for k in ("publish_ms","hbf_ms","score_ms")])
    print("paired recall delta CI vs",arms[i],quantiles((bootstrap(d["hits"],ad)-bootstrap(d["hits"],ref))/20480))
