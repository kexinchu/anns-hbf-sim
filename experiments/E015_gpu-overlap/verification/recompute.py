"""Independent T033 CPU audit. Run from repository root with a single BLAS thread."""
import csv
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

assert not sys.flags.optimize
EXP = Path("experiments/E015_gpu-overlap")
run = sys.argv[1]
assert run in ("overlap-001","overlap-002")
RUN = EXP/"results"/run
BASE = Path("build/tier30/spann")
cfg = json.loads((EXP/"configs/paired.json").read_text())
assert cfg == dict(seed=15015,queries=1024,batch=4,repeat=2,warmups=12,vram_gib=7,grid=[0,0,96,48],
                   qd=20000,fee_us=10,target=1.10)
eq = np.testing.assert_array_equal
same = lambda a,b: np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
meta = json.loads((RUN/"run.json").read_text())
assert meta["status"]=="completed" and meta["exit_code"]==0
assert meta["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
for group in [meta["source_versions"]["sha256"],meta["dataset"]["sha256"],meta["raw_sha256"]]:
    for path,expected in group.items():
        if run=="overlap-001" and path==str(EXP/"code/bench.py"):
            path = EXP/"configs/overlap-001-bench.py"
        with Path(path).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==expected,path
    print("hashes",len(group))
im = meta["dataset"]["page_image"]
st = Path(im["path"]).stat()
assert (st.st_size,st.st_mtime_ns)==(im["bytes"],im["mtime_ns"])
print("run",meta["started_at"],meta["finished_at"],meta["raw_sha256"])
print("CPU",sys.version,np.__version__)

r = dict(np.load("experiments/E011_gpu-delivery/results/paired-001/raw/batches.npz"))
z = dict(np.load(RUN/"raw/batches.npz"))
trace = dict(np.load(BASE/"staged/p35.npz"))
directory = dict(np.load(BASE/"directory.npz"))
eq(z["arms"],["serial","bulk","limit96","limit48"])
eq(z["data"].shape,(2048,8))
eq(z["initial"].shape,(2,))
assert np.isfinite(z["data"]).all() and np.isfinite(z["initial"]).all() and z["initial"].min()>0
eq(z["columns"],["trace_index","path","order","pages","wall_ms","write_gpu_ms","route_ms","peak_bytes"])
rng = np.random.default_rng(cfg["seed"])
perms = {i:rng.permutation(4) for i in range(256)}
expected = []
for rep in [0,1]:
    for batch in rng.permutation(256):
        for k,arm in enumerate(perms[batch][::1-2*rep]):
            expected.append([256*rep+batch,arm,k])
eq(z["data"][:,:3],expected)
order = np.empty((4,2,256),"i4")
for j,(index,arm,rank) in enumerate(expected):
    order[arm,index//256,index%256] = j
x = {k:v[order] for k,v in zip(z["columns"],z["data"].T)}
eq(x["order"][:,0]+x["order"][:,1],3)
assert x["peak_bytes"].max()<=cfg["vram_gib"]*2**30
print("peak GiB",x["peak_bytes"].max()/2**30)
# Align the E011 reference by trace index, not by original execution order.
idx = np.flatnonzero(r["data"][:,3]==list(r["arms"]).index("single"))
idx = idx[np.argsort(r["data"][idx,0])].reshape(2,256)
old = {k:v[idx] for k,v in zip(r["columns"],r["data"].T)}
eq(old["trace_index"].ravel(),np.arange(512))
eq(x["pages"],np.broadcast_to(old["pages"],(4,2,256)))
first_ms = 20e-3+4096/192e6
same(r["media_ms"][idx,1,2],first_ms+old["sink_ticks"]*old["pages"]/3e9)
eq(r["ids"][idx],trace["answers"].reshape(2,256,4,10))
truth = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
hits = sum(len(set(t)&set(a)) for t,a in zip(np.tile(truth,(2,1)),r["ids"][idx].reshape(-1,10)))
assert hits==19470
# Test the durations independently of the estimator.
wall,write,route = [x[k] for k in ["wall_ms","write_gpu_ms","route_ms"]]
assert (wall>0).all() and (write>0).all() and (route[:,:,:255]>0).all()
eq(route[:,:,-1],0)
assert np.all(wall>=route) and np.all(wall>=write-.01)
print("min wall - max(route,write)",(wall-np.maximum(route,write)).min(axis=(1,2)))
print("wall - summed stopwatch stages serial",np.quantile(wall[0]-write[0]-route[0],[0,.5,1]))
print("stage overlap indicator ms",np.mean(write+route-wall,axis=(1,2)))
print("write event GB/s",old["pages"].sum()*4096/write.sum(axis=(1,2))/1e6)
print("fraction active route with positive overlap indicator",
      ((write+route-wall)[:,:,:255]>0).mean(axis=(1,2)))
# Independent squared L2 with graph head vectors rounded to the same FP16 format.
Q = np.load("build/laion-ivf/graph-v1/query.npy")[:1024].astype("f8")
V = np.memmap(BASE/"index/SPTAGHeadVectors.bin","<f4","r",offset=8,shape=(len(directory["counts"]),512))
h = z["heads"][order]
a = z["active"][order]
eq(h[:,:,255],0)
eq(a[:,:,255],False)
heads = h[:,:,:255].reshape(4,2040,35)
masks = a[:,:,:255].reshape(4,2040,35)
assert heads.max()<len(V) and np.all(np.diff(np.sort(heads.astype("i8"),axis=-1),axis=-1)>0)
gold = trace["selected_heads"].reshape(2,1024,35)[:,4:].reshape(2040,35)
active = trace["active"].reshape(2,1024,35)[:,4:].reshape(2040,35)
changed = np.any(heads!=gold,axis=2)
diff = np.zeros((4,2040),bool)
against_serial = np.zeros_like(diff)
for i in range(2040):
    sets = [set(heads[k,i,masks[k,i]]) for k in range(4)]
    diff[:,i] = [s!=set(gold[i,active[i]]) for s in sets]
    against_serial[:,i] = [s!=sets[0] for s in sets]
for j in range(4):
    for i in range(0,2040,40):
        k = heads[j,i:i+40]
        query = Q[4+np.arange(i,i+len(k))%1020]
        delta = V[k].astype("f2").astype("f8")-query[:,None,:]
        score = np.einsum("...d,...d->...",delta,delta)
        assert np.diff(score,axis=1).min() >= -3e-6
        valid = ((score<=score[:,0:1]*1.8)|(score[:,0:1]*1.8<=.1)) & (directory["counts"][k]>0)
        eq(masks[j,i:i+len(k)],valid)
print("different rank / selected set vs archived / set vs serial",changed.sum(1),diff.sum(1),against_serial.sum(1))
print("eligible pairs",np.count_nonzero(~np.any(diff.reshape(4,2,255,4),axis=(0,1,3))))

# Candidate coverage is an upper bound only. The overlap benchmark did not rerank
# these newly measured heads. Look up IDs without loading the 85 GB image.
members = np.memmap(BASE/"posting_ids.i32","<i4","r")
ptr = directory["record_offsets"]
def coverage(i,hh,aa):
    actual = np.concatenate([directory["heads"][hh[:10]]]+[members[ptr[k]:ptr[k+1]] for k in hh[aa].astype(int)])
    return int(np.isin(truth[4+i%1020], actual, kind="sort").sum())
base_hits = np.array([coverage(i,gold[i],active[i]) for i in range(2040)])
cov = np.tile(base_hits,(4,1))
for k,i in np.argwhere(changed|diff):
    cov[k,i] = coverage(i,heads[k,i],masks[k,i])
print("GT10 membership coverage/20400",base_hits.sum(),cov.sum(1),"changes",(cov!=base_hits).sum(1))

# Reconstruct admissions and completions using one forward clock per run/pass.
# For W1, move every next route to the following batch before issuing its pages.
# For W2, start the next route with this receiver. Also test a filled W2 window.
time = np.zeros((4,2,256))
lat = np.zeros_like(time)
filled = np.zeros_like(time)
for k in range(4):
    for rep in range(2):
        end = np.zeros(256)
        start = np.zeros(256)
        clock = z["initial"][rep] if k else 0.
        for i in range(256):
            lead = old["map_ms"][rep,i]+old["sq_ms"][rep,i]+first_ms
            tail = old["cq_ms"][rep,i]+old["score_ms"][rep,i]
            if k:
                clock += lead+.010
                if i<255:
                    start[i+1] = clock
                clock += wall[k,rep,i]+tail
            else:
                start[i] = clock
                clock += z["initial"][rep] if i==0 else route[k,rep,i-1]
                clock += lead+wall[k,rep,i]-route[k,rep,i]+tail
            end[i] = clock
            time[k,rep,i] = lead+wall[k,rep,i]+tail+.010*(k>0)+(z["initial"][rep] if i==0 else 0.)
        same(clock,time[k,rep].sum())
        lat[k,rep] = end-start
        filled[k,rep] = end-np.r_[0.,0.,end[:-2]] if k else lat[k,rep]
        assert (filled[k,rep] >= lat[k,rep]-1e-10).all()

file = "overlap.csv" if run=="overlap-001" else "overlap-002.csv"
with (EXP/"analysis"/file).open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==4
count = np.random.default_rng(15015).multinomial(256,[1/256]*256,size=5000)
author = time.sum(1)@count.T
boot = np.random.default_rng(33015).integers(256,size=(5000,256))
independent = time.sum(1)[:,boot].sum(axis=-1)
keep = np.r_[~np.any(diff.reshape(4,2,255,4),axis=(0,1,3)),False]
print("initial",z["initial"])
for k,row in enumerate(rows):
    name = row.pop("arm")
    assert name==z["arms"][k]
    lo,hi = np.quantile(author[0]/author[k],[.025,.975])
    duration = time[k].sum()
    v = dict(wall_ms=wall[k].mean(),route_next_ms=route[k].sum()/510,
             write_event_ms=write[k].mean(),gain_stage_us=(wall[0]-wall[k]).sum()/512*1000,
             route_changed=changed[k].sum(),lists_changed=diff[k].sum(),qps=2048000/duration,
             retention=time[0].sum()/duration,lo=lo,hi=hi,mean_ms=lat[k].mean(),p99_ms=np.quantile(lat[k],.99),
             peak_gib=x["peak_bytes"][k].max()/2**30,physical_gbs=old["pages"].sum()*4096/duration/1e6,
             useful_gbs=old["distinct_ids"].sum()*1024/duration/1e6)
    assert row.keys()==v.keys()
    for key,expected in v.items():
        same(float(row[key]),expected)
    print(name,"QPS ratio", v["qps"],v["retention"],"CI",np.quantile(independent[0]/independent[k],[.025,.975]),
          "mean P99",v["mean_ms"],v["p99_ms"],"closed",filled[k].mean(),np.quantile(filled[k],.99))
    if k:
        earlier = x["order"][0]<x["order"][k]
        print("pass ratios", time[0].sum(axis=1)/time[k].sum(axis=1),"serial before/after",
              [time[0][m].sum()/time[k][m].sum() for m in [earlier,~earlier]],
              "same active sets",time[0][:,keep].sum()/time[k][:,keep].sum(),
              "no fee",time[0].sum()/(duration-5.12))
        faster = time[k].sum(0)<time[0].sum(0)
        print("faster paired batches",faster.sum(),"of 256")
print("checked all CSV cells",file)
