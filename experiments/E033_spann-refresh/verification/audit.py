"""T111 independent input and read-disturb audit. Run under the verifier CPU lock."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

E = Path("experiments/E033_spann-refresh")
V = E / "verification"
D = Path("experiments/E025_shared-page/results/gpu-001/raw")
N = Path("experiments/E031_spann-segment-submit/results")
R = N / "replay-confirm-001/raw"
S = N / "scores-001/raw"
K = "early_262144"
HZ = 3_000_000_000


def checked(p, digest=None):
    if digest is None:
        obj = json.loads((p.parents[1] / "run.json").read_text())
        assert obj["status"] == "completed" and obj["exit_code"] == 0, p
        digest = obj["raw_sha256"][str(p)]
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, p
    return p


def rows(p):
    with checked(p).open() as f:
        return list(csv.DictReader(f))


def check(row, **values):
    for k, v in values.items():
        assert math.isclose(float(row[k]), float(v), rel_tol=1e-10, abs_tol=1e-9), (k, row[k], v)


def phase(seed, x):
    return np.floor(np.random.default_rng(seed).random(40000) * x).astype("i8")


def baseline():
    sources = json.loads(checked(R / "replay_manifest.json").read_text())["archived_sha256"]
    def frozen(p):
        return checked(p, sources[str(p)])
    times = np.load(checked(R / "timeline.npz"))
    scores = np.load(checked(S / "keys.npz"))
    trace = np.load(frozen(D / "trace.npz"))
    gt = np.load(frozen(Path("build/laion-ivf/scale/data/30m.gt.npy")))[256:1280, :10]
    p35 = np.load(frozen(Path("build/tier30/spann/staged/p35.npz")))["answers"]
    pages = np.memmap(frozen(D / "old.pages.i32"), "<i4", "r")
    cuts = trace["cuts"]
    assert cuts[0] == 0 and cuts[-1] == len(pages) == 31143678 and len(cuts) == 33
    masks = np.memmap(frozen(D / "masks.u8"), "u1", "r", shape=pages.shape)
    refs = np.memmap(frozen(D / "refs.u16"), "<u2", "r", shape=pages.shape)
    width = np.array([0] + [max(j for j in range(4) if bits >> j & 1) + 1 -
                            min(j for j in range(4) if bits >> j & 1) for bits in range(1, 16)])
    pop = np.array([i.bit_count() for i in range(16)])
    meta = times[K + "_meta"]
    log = times[K]
    ticks = lambda ms: np.rint(ms * HZ).astype("i8")
    anchor = {r["rep"]: r for r in rows(R / "passes.csv") if r["scenario"] == "early" and r["grain"] == "262144"}
    print("anchors", list(anchor))
    timings = []
    io = []
    hist = np.zeros((32, 40000), "i8")
    answers = []
    data = []
    for b, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        ids = pages[lo:hi]
        assert ids[0] >= 0 and ids[-1] < 7500000 and (np.diff(ids) > 0).all()
        q, unit = np.divmod(ids, 20000)
        blk = (q // 256) * 20000 + unit
        assert (blk % 20000 % 64 == unit % 64).all()
        hist[b] = np.bincount(blk, minlength=40000)
        mask = masks[lo:hi]
        assert 1 <= mask.min() <= mask.max() <= 15
        wire = width[mask].sum() * 1024
        useful = pop[mask].sum() * 1024
        nr = int(refs[lo:hi].sum())
        assert tuple(meta[b, 1:4]) == (hi-lo, nr, lo)
        i = 32 * (b // 16)
        segment = log[i:i+32]
        segment = segment[segment[:, 0] == meta[b, 0]]
        assert np.array_equal(segment[:, 1], [0,1]) and segment[:, 15].sum() == nr
        assert segment[:, 14].sum() == len(ids)
        admit, front, issue, finish = ticks(segment[0, 2]), ticks(segment[0, 3]), ticks(segment[0, 5]), ticks(segment[1, 10])
        assert admit <= front <= issue < finish
        timings.append((admit, front, issue, finish))
        io.append((len(ids), nr, wire, useful))
        keys = scores[f"b{b}_g262144"]
        np.testing.assert_array_equal(keys, scores[f"b{b}_g0"])
        np.testing.assert_array_equal(keys, trace["keys"][b, 0, -1])
        answers.append(keys.astype("u4"))
    answers = np.concatenate(answers)
    np.testing.assert_array_equal(answers, p35)
    assert (np.diff(np.sort(answers,axis=1), axis=1) > 0).all()
    hits = np.array([len(set(truth) & set(pred)) for truth,pred in zip(np.tile(gt,(2,1)), answers)])
    assert hits.reshape(2,-1).sum(1).tolist() == [9735,9735]
    timings = np.array(timings)
    io = np.array(io)
    assert io.sum(0).tolist() == [31143678, 80870579, 70922326016, 69640472576]
    for rep, selection in [(0, slice(0,16)),(1,slice(16,32)),(-1,slice(None))]:
        sample = timings[selection]
        dur = sample[:,3] - sample[:,0]
        total = int(sample[15::16,3].sum()) / HZ
        latency = np.repeat(dur / HZ, 64)
        p,n,w,u = io[selection].sum(0)
        e = dict(ms=total, qps=len(latency)*1000/total, mean_ms=latency.mean(), p99_ms=np.percentile(latency,99),
                 useful_bytes=u, wire_bytes=w, pages=p, scored=n, recall=9735/10240, max_qd=20000)
        print(rep,e)
        if rep >= 0: check(anchor[str(rep)],**e)
        else:
            key = next(key for key in anchor if key not in ('0','1'))
            check(anchor[key],**e)
    total = hist.sum(0)
    print("block ID, reads and per-die counts")
    print("nonempty", np.count_nonzero(total), "zero", np.count_nonzero(total == 0),
          "per-block min,median,p99,max", np.quantile(total,[0,.5,.99,1]), "argmax", total.argmax())
    dies = np.bincount(np.arange(40000)%20000%64, weights=total)
    print("per die min,max",dies.min(),dies.max(), "hash-counts-le64", hashlib.sha256(total.astype("<i8").tobytes()).hexdigest())
    print("if uniformly distributed initial read counters",[(x,total.sum()/x) for x in (100000,1000000,10000000)])
    print("PASS E031 baseline, GPU keys vs GT, physical block counts")
    return timings,io,hist,meta,times

if __name__ == "__main__":
    baseline()
