"""T212 read-only audit. Run from the repository root. No adapter imports or hardware runs."""
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
E = Path("experiments/E057_tuned-recall")
R = E / "results"
OLD = Path("experiments/E055_recall-h200")
S = Path("experiments/E050_serial-sharing/results")
PRICE = Path("experiments/E046_motivation-sg3/results/price-002/raw/prices.json")
CLOCK = Path("experiments/E047_h200-comparison/results/build-001/raw/replay")
N = 1024
GIB = 2**30
PARTIAL = sys.argv[1:] == ["--partial"]
assert PARTIAL or not sys.argv[1:]
WIDTH = dict(bang=[160], spann=[16,32,64,96,112,128,144,160,256], rummy=[4,8,16,32,64],
             cagra=[4,8,16,24,32,48,64,80,88,96,104,112,120,128,160],
             ivf=[4,8,16,32,64,96,112,120,128,256])
WIDTH["fusion"] = WIDTH["ivf"]
ANCHORS = {
    ("bang_pq128_l077",160): Path("experiments/E052_bang-b160/results/clock-001/raw"),
    ("spann_p35",160): S/"clock-spann-001/raw",
    ("rummy_p300",16): S/"clock-rlow-001/raw",
    ("ivf_p350",120): S/"clock-ivf-001/raw",
    ("fusion_p350",96): S/"clock-ivf-001/raw",
}


def rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(None)
def manifest(run):
    data = json.loads((run/"run.json").read_text())
    assert data["status"] == "completed", run
    return data["raw_sha256"]


def checked(f):
    data = f.read_bytes()
    assert digest(data) == manifest(f.parents[1])[str(f)], f
    return data


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-9), (a, b)


def array(path, key="answers"):
    with np.load(path) as z:
        return z[key][:N]


def baseline(row):
    """Recount distinct E055 top-10 IDs even where the L0 input stores only their digest."""
    point = row["point"]
    with np.load(row["source"]) as z:
        if "answers" in z:
            a = z["answers"]
        elif point.startswith("cagra"):
            a = graph_ids[int(point[-3:]), :, :, 0]
        elif point.startswith("spann"):
            p = int(point.split("_p")[1])
            if str(z["answer_sha"]):
                a = array(f"build/tier30/spann/staged/p{p}.npz")
            else:
                a = array(OLD/"results/lists-003/raw/verified_answers.npz",f"spann_p{p:03d}_r0_answers")
        else:
            p = int(point.split("_p")[1])
            a = array(f"build/tier-frontier/rummy/30m.p{p}.n1024.npz" if p in {80,160,320,480}
                      else f"experiments/E046_motivation-sg3/results/actual-rummy-002/raw/p{p}.npz")
        assert a.shape == (N,10) and 0 <= a.min() and a.max() < 30_000_000
        assert np.all(np.diff(np.sort(a.astype("i8"),axis=1),axis=1)>0)
        h = (a[:,:,None] == truth[:,None,:]).any(2).sum(1)
        assert np.array_equal(h, z["hits_q" if "hits_q" in z else "hits"])
        assert h.sum() == int(row["hits"]) and h.sum()/10240 == float(z["recall"])
        close(h.sum()/102.4, row["recall_at_10_pct"])
        return a,h


def rate(samples,blocks):
    ratio = 67/14.56128
    factor = ratio * (min(132,blocks)/132) / (min(24,blocks)/24)
    us = np.median(samples)
    return min(us, max(1., us / min(ratio,max(1.,factor))))


def queue(n, stage):
    rem = n % knots[-1]
    vals = tariff[stage]
    return vals[-1]*(n//knots[-1]) + np.where(rem, np.interp(rem,knots,vals), 0.)


def graph_counts():
    """Count first visits per query in the E055 graph walk, independent of batch boundaries."""
    stream = np.frombuffer(checked(OLD/"results/cagra-002/raw/visits.bin"),"<u4")
    pos = 0
    stamps = np.zeros(9_375_000, dtype="i2")
    records = [[] for _ in range(N)]
    for step in range(129):
        for q in range(N):
            for odd in (True,False):
                num = int(stream[pos])
                pos += 1
                if step or not odd:
                    records[q].append(stream[pos:pos+num])
                else:
                    assert not num
                pos += num
    assert pos == len(stream)
    counts = np.array([[len(r) for r in rec] for rec in records])
    pages = np.zeros_like(counts)
    for q, rec in enumerate(records):
        phases = np.repeat(np.arange(257), counts[q])
        ids = np.concatenate(rec)
        addr = np.where(phases%2, ids//16+7_500_000, ids//4)
        assert addr.max() < len(stamps)
        # Minimum stage for each physical page read by this query.
        stamps[addr] = 257
        np.minimum.at(stamps,addr,phases)
        pages[q] = np.bincount(stamps[np.unique(addr)],minlength=257)
    return pages,counts


@lru_cache(None)
def graph_price(b):
    out = {}
    for tag, samples in graph_cal[str(b)].items():
        assert len(samples) == 12
        blocks = {"clear0":128*b,"finish0":math.ceil(10*b/64)}.get(tag,b)
        floor = 0.
        if tag == "clear0":
            floor = 262144*b/4.8e6
        if tag.startswith("score"):
            floor = 1040*b*int(tag[5:])/4.8e6
        out[tag] = max(floor,rate(samples[3:],blocks))
    return out


@lru_cache(None)
def graph_batch(b):
    cuts = np.arange(0,N,b)
    pages = np.add.reduceat(graph_pages,cuts,axis=0)
    widths = np.maximum.reduceat(graph_widths[:,::2],cuts,axis=0)
    cost = np.zeros_like(widths,dtype="f8")
    for i,start in enumerate(cuts):
        t = graph_price(min(b,N-start))
        score = [0.] + [t[f"score{j}"] for j in range(8,129,8)]
        cost[i] = np.take(score,(widths[i]+7)//8)+t["vec128"]+t["adj2"]
        cost[i,0] += t["clear0"]+t["finish0"]-t["adj2"]
    return pages,cost


def validate_graph(md,z):
    b = md["b"]
    cap = int(md["point"][-3:])
    pages,app = graph_batch(b)
    n = pages[:,:2*cap+1]
    assert md["shared"] == 120_000_000
    assert md["private"] == (60_000_000+262144)*b + 64*2**20 + 4096*n.sum(1).max()
    assert 32*n.max() == md["sqcq"]
    if "cuts" in z:
        assert np.array_equal(n[n>0],np.diff(z["cuts"]))
        assert np.array_equal(np.where(n>0)[0],z["batch"])
        close(app[:,:cap+1].sum(),md["app_us"])


@lru_cache(None)
def spann_requests(p):
    with np.load(OLD/f"results/lists-002/raw/spann_p{p}.npz") as t:
        path = f"build/tier30/spann/staged/p{p}.npz" if str(t["answer_sha"]) else str(t["evidence_path"])
    with np.load(path) as z:
        ids = z["selected_heads"][:N,:p]
        mask = z["active"][:N].astype(bool)
    with np.load("build/tier30/spann/directory.npz") as directory:
        records = directory["counts"].astype("i8")[ids]
    pages = (1028*records+4095)//4096
    scratch = 100 + 80*((records+63)//64)
    return (pages*mask).sum(1),(scratch*mask).sum(1)


def capacity(md,z):
    m,p,b = md["method"],md["point"],md["b"]
    if m=="cagra":
        validate_graph(md,z)
    elif m=="spann":
        count = int(p.split("_p")[1])
        pages,scratch = spann_requests(count)
        peak = np.add.reduceat(pages,np.arange(0,N,b)).max()
        assert md["sqcq"]==32*peak and pages.sum()==z["read_pages"]
        assert md["private"]==4096*peak+b*(2172+24*count)+np.add.reduceat(scratch,np.arange(0,N,b)).max()
    elif m=="rummy":
        lists = b*int(p.split("_p")[1])
        assert md["sqcq"]<=32*8192
        assert md["private"]==2**25+b*(2**17+2128)+lists*(16+4*math.ceil(b/32)+80*b)
    elif m=="bang":
        pq,l = map(int,p[7:].split("_l"))
        peak = np.add.reduceat(np.diff(z["cuts"]),np.r_[0,np.flatnonzero(np.diff(z["batch"]))+1]).max()
        lane = 801337+1024*(pq-128)+2073*(l-77)
        assert md["shared"]==3957857275+(pq-128)*30000004
        assert md["private"]==b*(lane+2048)+9+4112*peak+len(z["batch"])*(12*b+4)
    elif "cuts" in z:
        n = np.diff(z["cuts"]).reshape(-1,2 if m=="ivf" else 4)
        peak = max(n[:,0].max(),n[:,1:].sum(1).max())
        assert peak==z["landing_pages"] and md["private"]>=4096*peak


truth = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280,:10]
assert digest(truth.tobytes()) == "e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16"
assert digest(np.load("build/laion-ivf/graph-v1/query.npy")[:N].tobytes()) == "cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b"
graph_ids = np.frombuffer(checked(OLD/"results/cagra-002/raw/answers.bin"),"<u4").reshape(129,N,10,2)
answers = {r["point"]:baseline(r) for r in rows(OLD/"analysis/points.csv")}
expected = {(p,b) for p in answers for b in WIDTH[p.split("_")[0]]}
expected.update((f"spann_p{x}",b) for x in (64,68,96) for b in (48,72,80,84,85,88))
assert len(answers)==116 and len(expected)==960
print("E055 recall checked",len(answers),flush=True)
graph_pages,graph_widths = graph_counts()
graph_cal = json.loads(checked(R/"gpu-001/raw/price.json"))
fees = json.loads(checked(PRICE))
knots = [r["n"] for r in fees]
assert knots[0]==1 and knots[-1]==524288
tariff = {s:[rate(f[s],math.ceil(f["n"]/256)) for f in fees] for s in ("sq","cq")}
clock_sha,price_sha = digest(checked(CLOCK)),digest(checked(PRICE))


def replay_cost(z, md, txt):
    """Check the queue and application times against both the trace and the SG3 input table."""
    n = np.diff(z["cuts"])
    batches = z["batch"]
    assert z["cuts"][0] == 0 and n.min()>0 and n.max()*32 == md["sqcq"]
    assert md["rounds"] == len(n) == len(batches) and md["pages"] == n.sum()
    assert (np.diff(batches)>=0).all() and np.array_equal(np.unique(batches),np.arange(math.ceil(N/md["b"])))
    if "spans" in z:
        spans = z["spans"]
        edges = z["list_cuts"]
        assert edges[0] == 0 and edges[-1] == len(spans) and (np.diff(edges)>0).all()
        assert np.array_equal(n,np.add.reduceat(spans[:,1].astype("i8"),edges[:-1]))
    if "useful_bytes" in z:
        assert z["useful_bytes"].sum() == md["useful"]
    pre, post = z["pre_us"], z["post_us"]
    assert pre.shape == post.shape == n.shape and min(pre.min(),post.min())>=0
    close((pre+post).sum(),md["app_us"])
    md["by_batch"] = np.add.reduceat(pre+post,np.r_[0,np.nonzero(np.diff(batches))[0]+1])
    tbl = checked(txt)
    assert digest(tbl) == md["table_sha"]
    t = np.fromstring(tbl,dtype="i8",sep=" ").reshape(len(n),8)
    assert np.array_equal(t[:,0],n) and np.array_equal(t[:,1],batches)
    assert not t[:,4:6].any() and np.array_equal(t[:,2::2],t[:,3::2])
    for label,app,col in (("sq",pre,2),("cq",post,6)):
        cost = queue(n,label)
        close(cost.sum(),md[label+"_us"])
        assert np.max(np.abs(t[:,col]-(app+cost)*3e6)) < 0.501
    return int(t[:,2::2].sum())


def audit(meta):
    md = json.loads(checked(meta))
    p,b,m = md["point"],md["b"],md["method"]
    key = (p,b)
    f = Path(md["input"])
    assert key in expected and m == p.split("_")[0] and md["w"]==1
    assert md["clock_sha"] == clock_sha and md["price_sha"] == price_sha
    assert Path(md["clock"])==CLOCK and Path(md["price"])==PRICE
    assert md["input_sha"] == manifest(f.parents[1])[str(f)]
    assert f.stem == f"{p}_b{b}" and meta.name==f.stem+".meta.json"
    svc = meta.with_name(f.stem+".json")
    txt = meta.with_name(f.stem+".txt")
    a,h = answers[p]
    with np.load(f,allow_pickle=False) as z:
        assert int(z["B"])==b and str(z["point"])==p and str(z["method"])==m
        assert "level" not in z or str(z["level"])=="L0"
        assert md["hits10"]==h.sum() and md["recall"]==h.sum()/10240==float(z["recall"])
        for k in ("hits","hits_q"):
            if k in z:
                assert np.array_equal(h,z[k])
        if "answers" in z:
            assert np.array_equal(a,z["answers"])
        if "answer_sha" in z:
            assert digest(a.tobytes())==str(z["answer_sha"])
        assert int(z["shared_bytes"])==md["shared"]>=0 and int(z["private_bytes"])==md["private"]>=0
        if "max_pages" in z:
            assert 32*int(z["max_pages"])==md["sqcq"]
        assert md["shared"]+md["private"]+md["sqcq"]==md["bytes"]
        capacity(md,z)
        md.update(metadata=str(meta),service="")
        if md["bytes"]>7*GIB:
            assert md["status"]=="vram" and not svc.exists() and not txt.exists()
            assert "qps" not in md and "mean_ms" not in md
            if "cuts" in z:
                assert int(np.diff(z["cuts"]).max())*32==md["sqcq"]
            return key,md
        assert not int(z.get("invalid",0)) and ("answers" in z or "answer_sha" in z)
        ticks = replay_cost(z,md,txt)
    md["service"] = str(svc)
    raw = checked(svc)
    v = json.loads(raw)
    assert v["pages"] == v["hits"]+v["sense"] == md["pages"]
    assert v["rx"]==4096*v["pages"] and v["wire_sum_ps"]==21334*v["pages"]
    assert 0<v["peak_qd"]<=20000 and v["gpu"]==v["nominal"]==ticks
    assert 0<=v["wall"]-v["live_time"]-ticks<=2*md["rounds"]
    times = np.array(v["batches"],dtype="i8")
    assert times.shape==(math.ceil(N/b),2) and times[0,0]==0 and times[-1,1]==v["wall"]
    assert np.array_equal(times[1:,0],times[:-1,1])
    durations = times[:,1]-times[:,0]
    assert min(durations)>0 and durations.sum()==v["wall"]
    queries = durations[np.arange(N)//b]
    mean = int(queries.sum())/(N*3e9)
    qps = N*3e12/int(durations.sum())
    assert md["status"]==("pass" if int(queries.sum())<=N*30_000_000_000 else "latency")
    close(qps,md["qps"])
    close(mean,md["mean_ms"])
    close(durations[:N//b].mean()/3e9,md["full_mean_ms"])
    close(np.percentile(queries,99)/3e9,md["p99_ms"])
    close(v["wall"]/3e6,md["wall_us"])
    close((v["wall"]-ticks)/3e6,md["device_us"])
    md["wall_ticks"] = v["wall"]
    md["hbf_any_pct"] = 300*v["wire_any_ps"]/v["wall"]
    md["queue_us"] = md["sq_us"] + md["cq_us"]
    md["hbf_us"] = md["device_us"]
    for suffix,delta in (("plus20",.2),("minus20",-.2)):
        changed = queries/3e6 + delta*md["by_batch"][np.arange(N)//b]
        md[f"mean_app_{suffix}_ms"] = changed.mean()/1000
        md[f"qps_app_{suffix}"] = 1.024e9/(md["wall_us"]+delta*md["app_us"])
    del md["by_batch"]
    if key in ANCHORS:
        prev = ANCHORS[key]/f"{m}_b{b}_L0.json"
        prior = json.loads(checked(prev.with_suffix(".meta.json")))
        assert checked(prev)==raw and prior["packed"]==md["packed_sha"]
        assert prior["vram"]==md["bytes"] and prior["recall"]==md["recall"]
        assert prior["table_sha"]==md["table_sha"]
        print("identical",p,b,qps,mean,flush=True)
    return key,md


result = {}
for run in sorted(R.glob("clock-*")):
    if json.loads((run/"run.json").read_text())["status"] != "completed":
        continue
    for meta in sorted((run/"raw").glob("*.meta.json")):
        try:
            key,md = audit(meta)
        except Exception:
            print("failed at",meta,flush=True)
            raise
        assert key not in result
        result[key] = md
print("raw rows",len(result),Counter(d["status"] for d in result.values()),flush=True)
if PARTIAL:
    sys.exit(0)
assert set(result)==expected and ANCHORS.keys()<=result.keys()


def check_short_scans():
    """Rebuild IVF short-scan charges and pool increments, including serialized nprobe=600."""
    cost = {}
    for run in ("ivf-trace-001","ivf-edge-002"):
        for row in rows(CLOCK.parents[2]/run/"raw/calibration.csv"):
            if row["stage"]=="short":
                cost[int(row["B"])] = float(row["host_us"]),float(row["target_us"])
    ratios = {(int(r["B"]),int(r["nprobe"])):float(r["ratio"])
              for r in rows(R/"ivf-cal-004/raw/calibration.csv")}
    growth = {(int(r["B"]),int(r["p"])):int(r["peak"])-int(r["loaded"])
              for r in rows(R/"ivf-memory-001/raw/memory.csv")}
    parts = {112:[64,32,16],120:[64,32,16,8],128:[64,64],256:[64]*4}
    for (p,b),d in result.items():
        m = d["method"]
        if m not in ("ivf","fusion"):
            continue
        probe = int(p.split("_p")[1])
        anchor = result[m+"_p350",b]
        group = parts if probe==600 else {256:[64]*4}
        expected_cost = []
        used = []
        for start in range(0,N,b):
            size = min(b,N-start)
            scans = group.get(size,[size])
            used.extend(scans)
            assert sum(scans)==size
            expected_cost.append(sum(cost[w][0]+(cost[w][1]-cost[w][0])*ratios[w,probe] for w in scans))
        delta = max(growth.get((w,probe),0) for w in used)-growth.get((b,350),0)
        assert d["shared"]==anchor["shared"]+max(0,delta)
        with np.load(d["input"]) as z, np.load(anchor["input"]) as base:
            stride = 2 if m=="ivf" else 4
            np.testing.assert_allclose(z["short_us"],expected_cost,rtol=1e-10)
            app = z["pre_us"]-z["planner_us"]
            np.testing.assert_allclose(app[::stride],expected_cost,rtol=1e-10)
            assert d["private"]==anchor["private"]+4096*(int(z["landing_pages"])-int(base["landing_pages"]))
        if probe==600 and b in parts:
            assert d["status"]==("vram" if b==256 else "latency")


check_short_scans()


def table(name):
    return rows(E/"analysis"/(name+".csv"))


def key(row):
    return row["point"],int(row["batch"])


def check_rows(name, keys):
    data = table(name)
    assert len(data)==len(keys) and {key(x) for x in data}==set(keys),name
    for row in data:
        if name=="at95":
            assert row.pop("min_recall_pct")=="95"
        assert row == grid[key(row)],(name,key(row))


grid = {key(x):x for x in table("grid")}
assert set(grid)==expected and len(table("grid"))==len(grid)
for k,x in grid.items():
    d = result[k]
    assert x["method"]==d["method"] and x["status"]==d["status"]
    assert x["metadata"]==d["metadata"] and x["source"]==d["input"] and x["clock"]==d["service"]
    assert int(x["tail"])==N%k[1] and int(x["batches"])==math.ceil(N/k[1])
    assert int(x["hits"])==d["hits10"]
    close(x["recall_at_10_pct"],d["recall"]*100)
    close(x["peak_gib"],d["bytes"]/GIB)
    for c in ("qps","mean_ms","p99_ms","full_mean_ms","pages","rounds","wall_us","app_us",
              "queue_us","hbf_us","hbf_any_pct","qps_app_plus20","qps_app_minus20",
              "mean_app_plus20_ms","mean_app_minus20_ms"):
        if d["status"]=="vram":
            assert not x[c]
        else:
            close(x[c],d[c])


def best(keys):
    return min(keys,key=lambda k:(result[k]["wall_ticks"],k[1]))


passed = {k for k,d in result.items() if d["status"]=="pass"}
points = set()
for p in answers:
    counts = {d["pages"] for k,d in result.items() if k[0]==p and d["status"]!="vram"}
    assert len(counts)<=1,p
    eligible = [k for k in passed if k[0]==p]
    if eligible:
        points.add(best(eligible))
check_rows("points",points)
front = set()
thresholds = {}
scenarios = {}
for m in WIDTH:
    candidates = [k for k in expected if result[k]["method"]==m]
    valid = [k for k in candidates if k in passed]
    quality = {result[k]["hits10"] for k in valid}
    assert len(quality)>=3 and max(quality)>=9728
    # Sweep downward through the observed hit counts. Keep strict improvements in throughput.
    fastest = float("inf")
    for h in sorted(quality,reverse=True):
        group = [k for k in valid if result[k]["hits10"]==h]
        x = best(group)
        if result[x]["wall_ticks"] < fastest:
            front.add(x)
            fastest = result[x]["wall_ticks"]
    for t in (70,75,80,85,90,92,94,95,96,97,98):
        group = [k for k in valid if 100*result[k]["hits10"]>=t*10240]
        if group:
            thresholds[t,m] = best(group)
    for scenario,rate_key,gate in (("standard","qps","mean_ms"),("full_batches_also_fit","qps","full_mean_ms"),
                                   ("app_plus20","qps_app_plus20","mean_app_plus20_ms"),
                                   ("app_minus20","qps_app_minus20","mean_app_minus20_ms")):
        options = []
        for k in candidates:
            d = result[k]
            if d["hits10"]<9728 or d["status"]=="vram" or d[gate]>10:
                continue
            if scenario=="full_batches_also_fit" and k not in passed:
                continue
            options.append(k)
        if options:
            x = min(options,key=lambda k:(-result[k][rate_key],k[1]))
            scenarios[m,scenario] = x,result[x][rate_key],result[x][gate]
    x = thresholds[95,m]
    print(m,Counter(result[k]["status"] for k in candidates),"points",len(points.intersection(candidates)),
          "recalls",len(quality),"front",len(front.intersection(candidates)),"best",x,
          result[x]["hits10"],result[x]["qps"],result[x]["mean_ms"],result[x]["full_mean_ms"])
check_rows("frontier",front)
check_rows("at95",[thresholds[95,m] for m in WIDTH])
assert len(table("thresholds"))==len(thresholds)
for x in table("thresholds"):
    k = thresholds.pop((int(x.pop("min_recall_pct")),x["method"]))
    assert grid[k] == x
assert len(table("sensitivity"))==len(scenarios)
for x in table("sensitivity"):
    k,q,gate = scenarios.pop((x["method"],x["scenario"]))
    assert key(x)==k
    close(x["qps"],q)
    close(x["gate_ms"],gate)
ctrl = table("controls")
assert len(ctrl)==len({key(x) for x in ctrl})==34
assert [x for x in ctrl if int(x["reference"])]==sorted(table("anchors"),key=ctrl.index)
assert {key(x) for x in table("anchors")}==set(ANCHORS)
for x in ctrl:
    d = result[key(x)]
    prev = Path(x["previous"])
    assert checked(prev)==checked(Path(d["service"]))
    prior = json.loads(checked(prev.with_suffix(".meta.json")))
    assert prior["packed"]==d["packed_sha"]==x["page_sha256"]
    assert prior["table_sha"]==d["table_sha"]==x["table_sha256"]
    assert d["bytes"]==prior["vram"] and prior["recall"]==d["recall"]
    close(prior["useful"]*3000/d["wall_ticks"],x["useful_GBs"])
    for c in ("qps","mean_ms","hbf_any_pct"):
        close(x[c],d[c])
print("PASS",len(result),"rows",len(points),"winners",len(front),"frontier",len(ctrl),"reference replays")
