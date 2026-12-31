"""T165 conditional reconstruction of E028 archived aggregates.

Only the first read is uncovered if the preceding GPU work hides every
subsequent read. Under that condition the per-batch split below cancels in
aggregate QPS. No per-batch latency statistic is identifiable for these runs.
"""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from trace_ivf import ROOT, RAW, emit, check_truth, file_sha, old_group_ticks

OBJECT = "855c7278813cad1db339f9152c86c15ef8f03d51:experiments/E028_recall-qps-30m/analysis/run-points.csv"
EXP = Path(__file__).resolve().parents[1]


def archive_floor():
    clocks = []
    for p in (80, 160, 320, 480):
        f = np.load(RAW / f"rummy/30m.p{p}.n1024.npz")
        keep = np.ones(len(f["compute_ms"]), bool)
        keep[f["group_offsets"][:-1]] = False
        work = np.roll(f["compute_ms"] * 1000, 1)[keep]
        old = f["io_ms"][keep] * 1000
        assert np.all(work >= old)
        clocks.extend(work)
    assert len(clocks) == 31918
    return min(clocks)


def main(out, run):
    out.mkdir(parents=True, exist_ok=False)
    src = EXP / "results" / run
    assert json.loads((src / "run.json").read_text())["status"] == "completed"
    route = src / "raw/route.npz"
    captured = np.load(route)
    check_truth()
    lengths, starts = captured["lens"], captured["starts"]
    count = (lengths + 3) // 4
    assert np.array_equal(np.r_[0,np.cumsum(count[:-1])], starts)
    raw = subprocess.check_output(["git", "show", OBJECT], cwd=ROOT).decode()
    (out.parent / "run-points.csv").write_text(raw)
    rows = {int(r["setting"].split("=")[1]): r for r in csv.DictReader(io.StringIO(raw))
            if r["method"] == "RUMMY-style" and "rummy-001" in r["source"]}
    assert sorted(rows) == [200,260,300,320,365]
    floor = archive_floor()
    print("aggregate replay only, nonfirst GPU floor", floor, flush=True)
    for p in [80,160,320,480,300,200,260,365]:
        ids = captured[f"p{p}"]
        hit = (ids[:,:,None] == captured["truth_lists"][:,None,:]).any(axis=1).sum(axis=1)
        selected = [np.unique(group) for group in ids.reshape(256,4,p)]
        useful = [int(lengths[item].sum())*1024 for item in selected]
        npages = np.array([count[item].sum() for item in selected])
        if p in (80,160,320,480):
            archived = np.load(RAW / f"rummy/30m.p{p}.n1024.npz")
            old = archived["batches"]
            assert np.array_equal(hit.reshape(-1,4).sum(axis=1), old[:,6])
            assert np.array_equal(npages, old[:,4])
            assert np.array_equal(count[ids].reshape(256,-1).sum(axis=1), old[:,5])
            saved = EXP / f"results/ivf-001/raw/traces/rummy_p{p}.npz"
            with np.load(saved) as original:
                frozen = original["selected_lists"].reshape(256,4,p)
                assert all(np.array_equal(np.unique(group), recovered)
                           for group,recovered in zip(frozen, selected))
            print("validated archived routing, all 256 page sets",p,flush=True)
        if p not in rows:
            continue
        ref = rows[p]
        recall = hit.sum()/10240
        assert abs(recall - float(ref["recall_at_10"])) < 1e-12
        pages = np.empty(int(npages.sum()), "u4")
        cuts, batch, old_read = [0], [], []
        for b, lists in enumerate(selected):
            ends = np.r_[0,np.cumsum(count[lists])]
            lo = 0
            while lo < len(lists):
                hi = int(np.searchsorted(ends, ends[lo]+8192, side="right")-1)
                assert hi > lo
                begin = cur = cuts[-1]
                for idx in lists[lo:hi]:
                    n = int(count[idx])
                    pages[cur:cur+n] = np.arange(starts[idx], starts[idx]+n, dtype="u4")
                    cur += n
                old_read.append(old_group_ticks(pages[begin:cur])/3e3)
                cuts.append(cur)
                batch.append(b)
                lo = hi
        old_read = np.array(old_read)
        first = np.r_[True, np.diff(batch) != 0]
        assert np.count_nonzero(first) == 256
        assert old_read[~first].max() < floor
        measured_total = float(ref["mean_batch_ms"])*256*1000
        app = measured_total - old_read[first].sum()
        # A service-floor test, not an estimate of each batch's GPU duration.
        overlap = np.where(first, 0., floor)
        base = np.full(256, (app - overlap.sum())/256)
        assert np.min(base) > 0
        assert abs(base.sum() + np.maximum(overlap,old_read).sum() - measured_total) < 1e-6
        if p == 320:
            assert np.array_equal(np.rint(old_read*3e3), np.rint(archived["io_ms"]*3e6))
        rep = int(p == 320)
        emit(out, f"rummy_p{p}_r{rep}", "rummy", p, recall, pages,
             cuts, batch, base, overlap, useful, route, estimated=1, repeat=rep,
             archive_repeats=int(ref["repeats"]), archive_mean_batch_ms=float(ref["mean_batch_ms"]),
             archive_qps=float(ref["qps"]), archive_stage_floor_us=floor,
             archive_source=OBJECT, archive_sha256=file_sha(out.parent / "run-points.csv"),
             archive_first_us=old_read[first], archive_app_us=app)
        del pages


if __name__ == "__main__":
    main(Path(sys.argv[1]) / "traces", sys.argv[2])
