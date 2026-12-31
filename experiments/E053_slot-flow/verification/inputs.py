"""T195. Reconstruct the inherited workload from head ranks, physical rows and result keys."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
E39 = ROOT / "experiments/E039_gpu-ftl-sg3/results"
E46 = ROOT / "experiments/E046_motivation-sg3/results"
C = json.loads((ROOT / "experiments/E038_anns-sg3-replay/input/contract.json").read_text())
WT = Path(C["source_tree"])
OLD = WT / "experiments/E036_locality-service/results"
STORE = Path("/data/anns-hbf-e039-order/order-clock-001")
N = 11_559_448
G = 524_288
H = 111_727
TPS = 3_000_000_000_000
USE = 45_773_152_256


def sha(f):
    with Path(f).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def load(f):
    return json.loads(Path(f).read_text())


def source(f):
    base = ROOT if f.is_relative_to(ROOT) else WT
    run = next(a / "run.json" for a in f.parents if (a / "run.json").is_file())
    meta = load(run)
    assert meta["status"] == "completed" and meta["exit_code"] == 0
    assert sha(f) == meta["raw_sha256"][str(f.relative_to(base))], f
    return f


def ints(f):
    with Path(f).open() as fd:
        return [{k: int(v) for k, v in x.items()} for x in csv.DictReader(fd)]


def keys_and_pages():
    assert (C["batch_size"], C["hits_per_pass"], C["pages_per_pass"], C["useful_bytes_per_pass"]) == (64, 9742, N, USE)
    layout = np.load(source(OLD / "design-layout-001/raw/ranges.npz"))
    sizes = layout["count"].reshape(-1).astype(np.int64)
    first = layout["start_slot"].reshape(-1).astype(np.int64)
    assert len(sizes) == 2*H and not (first%4).any()
    assert (sizes >= 0).all() and (first[1:] >= first[:-1]+sizes[:-1]).all()
    rows = np.memmap(source(OLD / "design-layout-001/raw/rows.i32"), "<i4", "r").reshape(-1,4)
    assert rows.nbytes == 150_000_000
    fp = np.load(source(OLD / "design-route-001/raw/ranks.npz"))
    gemm = np.load(source(OLD / "host-routegemm-002/raw/ranks.npz"))
    keys = np.load(source(E39 / "score-004/raw/keys.npz"))
    ref = np.load(source(OLD / "host-rangescore-001/raw/answers.npz"))
    gt = ROOT / C["truth"]
    assert sha(gt) == C["truth_sha256"]
    truth = np.load(gt)[256:1280]
    checks = load(source(E39 / "order-gpu-001/raw/checks.json"))
    sizes0 = []
    for rep in range(2):
        p = f"p{rep}"
        assert np.array_equal(fp[p][:, :93], gemm[p][:, :93])
        assert np.array_equal(fp[p+"_seed"], gemm[p+"_seed"])
        src = STORE / f"list_fp32/commands{rep}.bin"
        assert sha(src) == checks["outputs"][str(src.resolve())]
        assert sha(STORE / f"list_gemm/commands{rep}.bin") == sha(src)
        commands = np.memmap(src, "<u4", "r").reshape(-1,4)
        assert commands.shape == (N,4)
        count = pairs = actual = hits = 0
        for i in range(16):
            sl = slice(64*i,64*(i+1))
            rank = fp[p][sl]
            picked = np.hstack((rank[:,:93],rank[:,:38]+H))
            assert (np.diff(np.sort(picked, axis=1),axis=1)>0).all()
            occurrences = np.bincount(picked.ravel(),minlength=2*H)
            lists = np.flatnonzero((occurrences>0)&(sizes>0))
            lens = (sizes[lists]+3)//4
            n = int(lens.sum())
            if rep == 0:
                sizes0.append(n)
            assert sizes0[i] == n and G < n <= 2*G
            # Each physical list covers consecutive aligned 4 KiB pages.
            span = np.repeat(first[lists]//4 - (lens.cumsum()-lens),lens)+np.arange(n)
            sq = commands[count:count+n]
            assert np.array_equal(sq[:,0],(span//16)*64)
            assert np.array_equal(sq[:,2],64+span%16)
            assert np.array_equal(sq[:,1],np.arange(n))
            assert np.array_equal(sq[:,3],2*i+1+np.arange(n)//G)
            ids = rows[span]
            payload = (ids>=0).sum(1)
            assert np.array_equal(np.add.reduceat(payload,lens.cumsum()-lens),sizes[lists])
            pairs += int(np.dot(payload,np.repeat(occurrences[lists],lens)))
            valid = np.sort(ids[ids>=0])
            actual += (1 + np.count_nonzero(valid[1:] != valid[:-1]))*1024
            count += n
            key = keys[f"keys{16*rep+i:02}"]
            assert np.array_equal(key,ref[f"plain{16*rep+i:02}"])
            low = key.astype(np.uint32)
            assert (np.diff(np.sort(low.astype(np.int64),axis=1),axis=1)>0).all()
            hits += int((low[:,:,None]==truth[sl,None,:]).any(2).sum())
        assert (count,pairs,actual,hits) == (N,49_491_635,USE,9742)
        print(f"pass {rep}: {count} ordered pages, {pairs} query-record pairs, {actual} useful bytes, {hits}/10240 inherited hits")
    footprint=load(source(E39/"score-004/raw/stats.json"))
    assert footprint["slot_bytes"] == 2*G*4096 and footprint["peak_bytes"] == 6_540_034_048
    print("E039 measured scoring fixture peak bytes",footprint["peak_bytes"],"including both slots",footprint["slot_bytes"])
    return sizes0


def references():
    for route in ("fp32","gemm"):
        total = wire = 0
        responses = []
        for rep in range(2):
            slot = E39 / f"order-clock-001/raw/list_{route}/r{rep}"
            s = load(source(slot / "stats.json"))
            group = ints(source(slot / "groups.csv"))
            if route == "fp32":
                w = E46/f"wire64-001/raw/r{rep}"
                aud = load(source(w/"stats.json"))
                wire += aud.pop("wire_any_ps") * 3
                assert aud == s and group == ints(source(w/"groups.csv"))
            assert s["wall_ticks"] == group[-1]["end"] and s["pages"] == N
            total += s["wall_ticks"]
            responses.extend(v["end"]-v["admit"] for v in group[1::2])
        qps = 2048*TPS/total
        useful = 2*USE*TPS/total/1e9
        assert round(qps,2)=={"fp32":38955.22,"gemm":39461.79}[route]
        print(f"{route}: {qps:.6f} QPS, {useful:.6f} GB/s, {sum(responses)/32*1000/TPS:.6f} ms mean, {max(responses)*1000/TPS:.6f} ms P99")
        if wire:
            assert round(100*wire/total,2)==73.32
            print(f"{route} transmission union / wall {100*wire/total:.6f}%")


if __name__ == "__main__":
    assert __debug__
    print("Independent check of E039/E046 source data")
    print("Batch page counts",keys_and_pages())
    references()
    print("PASS inherited workload and baseline")
