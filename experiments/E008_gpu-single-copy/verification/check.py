"""T018, read-only independent CPU audit of E008. Run at repository root."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

EXP = Path("experiments/E008_gpu-single-copy")
HERE = EXP/"verification"
BASE = Path("build/tier30/spann")
PRIOR = Path("experiments/E004_single-copy-layout/results/layout-001/raw")
GT = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
TRACE = dict(np.load(BASE/"staged/p35.npz"))
REF = json.loads((HERE/"reference-all.json").read_text())
W = np.array(REF["wait_ms"])
P = np.array(REF["pages"])
CFG = json.loads((EXP/"configs/paired.json").read_text())
assert CFG == dict(seed=80317,batch=4,inflight=1,probes=35,queries=1024,repeats=2,
                   warmups=2,block=6,vram_gib=7,depths=[512,4096,20000],min_retention=.9,rows=30_000_000)
assert W.shape == (512,2,3) and REF["depths"] == CFG['depths']
assert not sys.flags.optimize
# Check nominal-only reference saved before GPU output, and the additional QDs.
early = json.loads((HERE/"reference.json").read_text())
assert early["page_sha256"] == REF["page_sha256"] and early["fp64"] == REF["fp64"]
np.testing.assert_array_equal(early["pages"],P)
np.testing.assert_array_equal(early["wait_ms"],W[:,:,-1])
np.testing.assert_array_equal(TRACE["data"][:,:2],np.c_[np.arange(512)//256,np.arange(512)%256*4])
np.testing.assert_array_equal(TRACE["data"][:,6],P[:,0])
np.testing.assert_allclose(TRACE["data"][:,5],W[:,0,-1],atol=1e-9,rtol=0)
np.testing.assert_array_equal(np.load(PRIOR/"layout.npz")["pages"][:,[0,3]],P)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_run(run,n):
    folder = EXP/"results"/run
    r = json.loads((folder/"run.json").read_text())
    assert r['experiment_id']=="E008" and r['run_id']==run
    assert r['status']=="completed" and r['exit_code']==0
    assert r['source_versions']['git']=="c58dd196480cca6343c08d92487a59fa3953a584"
    hashes = {**r["source_versions"]["sha256"],**r["raw_sha256"],**r["dataset"]["sha256"]}
    for path,expected in hashes.items():
        assert file_sha(path)==expected, path
    im = r["dataset"]["page_image"]
    stat = Path(im["path"]).stat()
    assert (stat.st_size,stat.st_mtime_ns)==(im["bytes"],im["mtime_ns"])
    raw = dict(np.load(folder/"raw/batches.npz"))
    a = {name:col for name,col in zip(raw["columns"],raw["data"].T)}
    assert raw["data"].shape==(2*n,14) and np.isfinite(raw["data"]).all()
    assert raw["ids"].shape==(2*n,2,4,10)
    # Recreate the publication and execution order prior to sorting by trace row.
    rng = np.random.default_rng(80317)
    arm = rng.integers(0,2,n)
    order = []
    for group in np.array_split(rng.permutation(n),(n+5)//6):
        for rd in range(2):
            order.extend((j+rd*256,abs(int(arm[j])-rd)) for j in rng.permutation(group))
    np.testing.assert_array_equal(order,np.column_stack((a["trace_index"],a["single_first"])))
    i = np.argsort(a["trace_index"])
    b = {k:v[i] for k,v in a.items()}
    expected_indices = np.r_[0:n,256:256+n]
    np.testing.assert_array_equal(b["trace_index"],expected_indices)
    np.testing.assert_array_equal(b["single_first"][:n]+b["single_first"][n:],np.ones(n))
    hist = TRACE["data"][expected_indices]
    for j,name in enumerate(("repeat","query_offset","hits","route_ms")):
        np.testing.assert_array_equal(b[name],hist[:,j])
    np.testing.assert_array_equal(np.column_stack((b["old_pages"],b["tuple_pages"])),P[expected_indices])
    np.testing.assert_allclose(np.column_stack((b["old_wait_ms"],b["tuple_wait_ms"])),W[expected_indices,:,-1],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(raw["page_sha256"][i],np.array(REF["page_sha256"])[expected_indices])
    observed = raw["ids"][i]
    assert np.all((observed>=0)&(observed<30_000_000))
    assert np.all(np.diff(np.sort(observed,axis=-1),axis=-1)>0)
    for arm_id in range(2):
        chosen = observed[:,arm_id]
        np.testing.assert_array_equal(chosen,TRACE["answers"].reshape(512,4,10)[expected_indices])
        score = [sum(len(set(ids)&set(gt)) for ids,gt in zip(batch,GT[off:off+4]))
                 for batch,off in zip(chosen,b["query_offset"].astype(int))]
        np.testing.assert_array_equal(score,b["hits"])
    checks = 0
    for batch,items in REF["fp64"].items():
        if int(batch)%256>=n:
            continue
        j = np.flatnonzero(expected_indices==int(batch))[0]
        for lane,item in enumerate(items):
            assert item["query"]==int(b["query_offset"][j])+lane
            for arm_id in range(2):
                np.testing.assert_array_equal(item["fp64_ids"],observed[j,arm_id,lane])
            checks += 1
    for k in ("old_ms","indirect_ms","issue_ms","route_ms","peak_bytes"):
        assert np.all(b[k]>0)
    assert b["peak_bytes"].max() <= 7*2**30
    return b, dict(sha_checks=len(hashes),paired_batches=2*n,hits=int(b['hits'].sum()),
                   cpu_fp64_observations=checks,peak_gib=b["peak_bytes"].max()/2**30,
                   gpu_page_hashes_matched=2*n,ordered_top10_observations_per_arm=8*n)


def bounds(vec):
    return np.quantile(vec,[0.025,0.975])


def numbers(d):
    # Recompute grouped bootstrap using occurrence weights. Preserve draw seed for CSV comparison.
    draw = np.random.default_rng(8008).choice(256,size=(5000,256))
    w = np.array([np.bincount(row,minlength=256) for row in draw],dtype='f8')/256
    def boot(x):
        return w @ ((x[:256]+x[256:])/2)
    with (EXP/'analysis/components.csv').open() as f:
        components = list(csv.DictReader(f))
    assert len(components)==6
    for row in components:
        values = d[row["stage"]]
        np.testing.assert_allclose([values.mean(),*bounds(boot(values))],
            [float(row[k]) for k in ("mean_ms","lo","hi")],atol=1e-10,rtol=0)
    with (EXP/'analysis/service.csv').open() as f:
        service = {int(row["qd"]):row for row in csv.DictReader(f)}
    assert sorted(service)==REF["depths"]
    base = d["old_ms"]
    test = d["issue_ms"]+d["indirect_ms"]
    delta = test-base
    all_results = {}
    for k,q in enumerate(REF["depths"]):
        x = base+d["route_ms"]+W[:,0,k]
        y = test+d["route_ms"]+W[:,1,k]
        q0,q1 = [len(z)*4000/z.sum() for z in (x,y)]
        z0,z1 = bounds(boot(x)/boot(y))
        observed = dict(qd=q,recall=d["hits"].sum()/(512*40),replica_qps=q0,tuple_qps=q1,
            retained=q1/q0,lo=z0,hi=z1,replica_p99=np.quantile(x,.99),tuple_p99=np.quantile(y,.99),
            replica_ms=x.mean(),tuple_ms=y.mean(),
            budget_us=(x.mean()/.9-(base.mean()+d["route_ms"].mean()+W[:,1,k].mean()))*1000,
            cost_us=delta.mean()*1000,first_pass=x[:256].sum()/y[:256].sum(),
            second_pass=x[256:].sum()/y[256:].sum(),slower=int(np.count_nonzero(y[:256]+y[256:]>x[:256]+x[256:])))
        assert set(observed)==set(service[q])
        np.testing.assert_allclose(list(observed.values()),[float(service[q][name]) for name in observed],atol=1e-8,rtol=0)
        observed['remaining_us_at_90pct']=(x.mean()/.9-y.mean())*1000
        observed['arm_order_retention']=[x[d["single_first"]==j].mean()/y[d["single_first"]==j].mean() for j in range(2)]
        observed['wait_us_by_arm']=(W[:,:,k].mean(axis=0)*1e3).tolist()
        all_results[q]=observed
    return dict(retention=all_results,
        cost_change_us_by_first_0_1=[delta[d["single_first"]==j].mean()*1e3 for j in range(2)],
        cost_ci_us=bounds(boot(delta)*1000).tolist(),
        cost_change_us_by_pass=(delta.reshape(2,256).mean(axis=1)*1000).tolist(),
        pages_per_query=(P.mean(axis=0)/4).tolist(),matched_csv_numeric_fields=len(components)*3+len(service)*16,
        cpu_fp64_unique_queries=len({a["query"] for items in REF["fp64"].values() for a in items}))


_,smoke = verify_run('smoke-001',8)
data,paired = verify_run('paired-001',256)
print(json.dumps(dict(numpy=np.__version__,smoke=smoke,paired=paired,**numbers(data)),indent=2))
