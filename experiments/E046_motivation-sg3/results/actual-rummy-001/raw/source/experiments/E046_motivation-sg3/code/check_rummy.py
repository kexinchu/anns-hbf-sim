"""Verify RUMMY from raw group receipts without importing the E046 analyzer."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

EXP = Path(__file__).resolve().parents[1]


def data(rid):
    p = EXP / "results" / rid
    run = json.loads((p / "run.json").read_text())
    assert run["status"] == "completed", rid
    return p / "raw"


def main(out, runs):
    prices = json.loads((data("price-002") / "prices.json").read_text())
    grid = [x["n"] for x in prices]
    sq = [float(np.median(x["sq"])) for x in prices]
    cq = [float(np.median(x["cq"])) for x in prices]
    evidence = []
    for run in runs:
        raw = data(run)
        idx = json.loads((raw / "index.json").read_text())
        assert idx["sink"] == 49054
        lengths = {}
        paths = []
        for s, sequence in idx["groups"].items():
            path = Path(s)
            with np.load(path) as z:
                n = np.bincount(z["batch"])
                assert len(n) == len(sequence) == 256
                for key, nr in zip(sequence,n):
                    assert lengths.setdefault(key,nr) == nr
                if str(z["method"]) == "rummy":
                    paths.append(path)
        rows = {}
        for order in sorted(raw.glob("order*.txt")):
            keys = order.read_text().splitlines()
            if not keys:
                continue
            source = raw / order.name.replace("order","time")
            cursor = 0
            times = np.loadtxt(source, dtype="i8", ndmin=2)
            for key in keys:
                n = lengths[key]
                assert key not in rows
                rows[key] = times[cursor:cursor+n]
                cursor += n
            assert cursor == len(times)
        for path in paths:
            times = np.concatenate([rows[k] for k in idx["groups"][str(path)]])
            with np.load(path) as z:
                first = np.r_[True,np.diff(z["batch"]) != 0]
                pages = np.diff(z["cuts"])
                assert np.array_equal(pages,times[:,0]) and np.array_equal(pages,times[:,4])
                assert 0 < min(pages) <= max(pages) <= 8192
                assert np.count_nonzero(first) == 256
                estimated = bool(z["estimated"]) if "estimated" in z else False
                cost = times[:,1] / 3e6 + np.interp(pages, grid, sq) + np.interp(pages,grid,cq)
                old_gpu = z["overlap_us"]
                assert np.all(old_gpu[first] == 0)
                margin = np.min((old_gpu - cost)[~first])
                assert margin > 0, (path, margin)
                if estimated:
                    original = float(z["archive_mean_batch_ms"])*1000*256
                    old_first = z["archive_first_us"]
                    assert 0 <= max(old_first) < float(z["archive_stage_floor_us"])
                else:
                    source = EXP.parents[1] / str(z["source"])
                    assert hashlib.sha256(source.read_bytes()).hexdigest() == str(z["source_sha256"])
                    old = np.load(source)
                    original = old["batches"][:,3].sum()*1000
                    old_first = old["io_ms"][first]*1000
                    assert np.all(old_gpu[~first] > old["io_ms"][~first]*1000)
                direct = original - old_first.sum() + cost[first].sum()
                pipeline = z["base_us"].sum() + np.maximum(cost,old_gpu).sum()
                assert abs(direct-pipeline) < 1e-5
                result = dict(trace=path.name, estimated=estimated, batches=256,
                              nonfirst=int(sum(~first)), max_new_us=float(cost.max()),
                              min_margin_us=float(margin), first_mean_us=float(cost[first].mean()),
                              qps=1024e6/float(direct), formula_error_us=float(abs(direct-pipeline)))
                print(json.dumps(result),flush=True)
                evidence.append(result)
    (out / "rummy.json").write_text(json.dumps(evidence,indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
