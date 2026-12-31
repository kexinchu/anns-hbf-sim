"""T005. Independent check using an alternative heap with per-channel completion slots."""
import csv
import hashlib
import heapq
import json
from pathlib import Path
import subprocess

import numpy as np

E = Path("experiments/E001_media-crossover")
RUN = E / "results/sweep-001"
RAW = RUN / "raw"
ANALYSIS = E / "analysis"
SP = Path("build/tier30/spann")
CFG = json.loads((E / "configs/grid.json").read_text())
TRUTH = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
GRIDS = {(q,3072) for q in CFG["qd"]} | {(20_000,r) for r in CFG["aggregate_gbs"]}


def independent_service(pages, qd, rate):
    # Units: 1/rate ns per integer tick. Since channel finish times are monotone,
    # queue head-of-line returns independently from pending sense completions.
    sense = []
    returned = []
    free = [0] * 20_000
    link = [0] * 16
    latest = 0
    for i, p in enumerate(pages):
        if i >= qd:
            while sense and (not returned or sense[0][0] <= returned[0]):
                done, channel = heapq.heappop(sense)
                link[channel] = max(link[channel], done) + 4096 * 16
                heapq.heappush(returned, link[channel])
            latest = heapq.heappop(returned)
        bank = p % 20_000
        free[bank] = max(latest, free[bank]) + 20_000 * rate
        heapq.heappush(sense, (free[bank], p % 16))
    while sense:
        done, channel = heapq.heappop(sense)
        link[channel] = max(link[channel], done) + 4096 * 16
    return max(link) / rate / 1e6


def hashcheck():
    run = json.loads((RUN / "run.json").read_text())
    assert run["exit_code"] == 0 and run["status"]=="completed"
    assert run["created_at"] <= run["started_at"] <= run["finished_at"]
    versions = run["source_versions"]
    assert subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip() == versions.pop("git_head")
    hashes = json.loads((RAW / "input-sha256.json").read_text())
    hashes.pop("generated:rates.cpp")
    for name, sha in (versions | hashes).items():
        if name == "slice:truth":
            buf = TRUTH.tobytes()
        elif name == "slice:queries":
            buf = np.load("build/laion-ivf/graph-v1/query.npy")[:1024].tobytes()
        else:
            buf = Path(name).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == sha, name
    print("Source/input fingerprints plus slices checked:", len(versions | hashes))


def extract(name, original, observed):
    inputs = np.load(original)
    answers = inputs["answers"]
    assert np.all(np.diff(np.sort(answers, axis=1), axis=1) > 0)
    hits = np.array([[g in answer for g in TRUTH[i % 1024]] for i,answer in enumerate(answers)])
    np.testing.assert_equal(hits, observed["hits"])
    assert hits.mean() >= .95
    offsets = inputs["offsets"]
    samples = {13, 79, 178}
    if len(answers)>1024:
        samples.add(423)
    waves = {}
    if name.startswith("spann"):
        rows = inputs["data"]
        np.testing.assert_equal(rows[:,3]+rows[:,4], observed["gpu_control_ms"])
        np.testing.assert_equal(rows[:,5], observed["nominal_ms"][:,0])
        directory = np.load(SP / "directory.npz")["offsets"]
        heads, active, requested = inputs["selected_heads"],inputs["active"],inputs["page_lists"]
        for i,row in enumerate(rows):
            sl = slice(i*4,i*4+4)
            assert row[0] == i // 256 and row[1] == i * 4 % 1024
            lists = sorted(set(heads[sl][active[sl]].tolist()))
            assert lists == requested[offsets[i]:offsets[i+1]].tolist()
            assert sum(int(directory[h+1] - directory[h]) for h in lists) == observed["pages"][i,0]
            if i in samples:
                waves[i,0] = [p for h in lists for p in range(directory[h],directory[h+1])]
    else:
        sw = inputs["gpu_sw_ms"]
        np.testing.assert_allclose(sw.sum(1), observed["gpu_control_ms"], atol=1e-12,rtol=0)
        candidates = inputs["candidates"]
        pageids = inputs["pages"]
        for i in range(len(sw)):
            start, split, end, empty = offsets[3*i:3*i+4]
            assert end == empty
            cold = pageids[start:split].tolist()
            raw = pageids[split:end].tolist()
            assert min(cold) >= 7_500_000
            assert sorted(set(cold))==cold
            selected = candidates[4*i:4*i+4]
            assert selected.shape == (4,256)
            assert raw == sorted(set((selected//4).ravel().tolist()))
            assert [len(cold), len(raw)] == observed["pages"][i].tolist()
            if i in samples:
                waves[i,0], waves[i,1] = cold, raw
    return waves


def verify():
    hashcheck()
    models = {"spann35":SP/"staged/p35.npz","spann40":SP/"staged/p40.npz",
              "spann34-file":SP/"isolated-p34/p34.npz","spann34-solo":SP/"staged-only34/p34.npz",
              "ivf350":Path("build/tier-frontier/ivf/30m.p350.w256.n1024.npz"),
              "ivf350-repeat":Path("build/tier30/ivf-sensitivity/30m.p350.w256.n1024.npz")}
    summaries = list(csv.DictReader((ANALYSIS / "sweep-001-metrics.csv").open()))
    metrics = {(r["method"],int(r["qd"]),int(r["link_gbs"])):r for r in summaries}
    assert len(metrics)==len(summaries)==len(GRIDS)*6
    stats = {}
    checked = 0
    for name, source in models.items():
        saved = dict(np.load(RAW/f"{name}.npz"))
        waves = extract(name, source, saved)
        assert set(map(tuple,saved["grid"]))==GRIDS
        recall = saved["hits"].mean()
        pages = saved["pages"].sum()
        gpu = saved["gpu_control_ms"]
        for idx,(q,r) in enumerate(saved["grid"].tolist()):
            waits = saved["wait_ms"][idx]
            if (q,r) == (20000,3072):
                np.testing.assert_allclose(waits,saved["nominal_ms"],atol=1e-10,rtol=0)
            if (q,r) in [(320,3072),(336,3072),(20_000,66),(20_000,68),(20_000,3072)]:
                for (i,j), page_list in waves.items():
                    reference = independent_service(page_list,q,r)
                    assert abs(reference - waits[i,j]) < 1e-10
                    checked += 1
            times = gpu + waits.sum(1)
            stats[name,q,r] = times.reshape(-1,256).mean(0)
            by_pass = times.reshape(-1,256).sum(1)
            check = dict(recall=recall,qps=len(times)*4000/sum(times),pages_q=pages/(len(times)*4),
                         wait_ms=waits.sum()/len(times),mean_ms=times.mean(),gpu_control_ms=gpu.mean(),
                         physical_gbs=pages*4096/sum(times)*1e-6,media_active_gbs=pages*4096/waits.sum()*1e-6,
                         p99_ms=np.quantile(times,.99),repeats=len(by_pass),pass1_qps=1024000/by_pass[0])
            if len(by_pass)==2:
                check["pass2_qps"]=1024000/by_pass[1]
            for key,value in check.items():
                expected = float(metrics[name,q,r][key])
                assert abs(expected-value) < 1e-8, (name,q,r,key,value,expected)
        print(name,"recall",recall,"barriers",saved["pages"].size)
    print("Independent two-heap checks:",checked,"summaries recomputed:",len(stats))
    cross = list(csv.DictReader((ANALYSIS / "sweep-001-crossings.csv").open()))
    pairs = list(csv.DictReader((ANALYSIS / "sweep-001-paired.csv").open()))
    crossings = []
    weights = np.random.default_rng(3451).multinomial(256,np.full(256,1/256),size=2000)
    previous = {}
    for p in pairs:
        a,b,axis = p["base"],p["compared"],p["axis"]
        value = int(p["value"])
        q,r = (value,3072) if axis=="qd" else (20000,value)
        delta = stats[a,q,r]-stats[b,q,r]
        ci = np.quantile((weights*delta).sum(1)/256,[.025,.975])
        np.testing.assert_allclose(ci,[float(p["boot025_ms"]),float(p["boot975_ms"])],rtol=0,atol=1e-10)
        assert abs(delta.mean()-float(p["ivf_minus_spann_ms"]))<1e-10
        key = a,b,axis
        if key in previous and previous[key][0] != (delta.mean() > 0):
            crossings.append((*key,previous[key][1],value))
        previous[key] = delta.mean()>0,value
    assert crossings == [(r["base"],r["compared"],r["axis"],int(r["low"]),int(r["high"])) for r in cross]
    print("Paired intervals and crossings:",len(pairs),len(crossings))
    print("Main:",crossings[:4])


if __name__=="__main__":
    verify()
