"""Reconstruct completed-load bandwidth, in decimal GB/s, from strict256 traces.

rerank_useful_gbs counts logical FP16 bytes for 256 full vectors per answer.
workload_useful_gbs adds the 460 bytes consumed by the decoder per nonresident
extension (64 signs, 384 long code, 8 factors, 4 list ID). Reused records count
once per logical use. Resident index scans and intermediate arrays are excluded.
path_read_gbs is the compact raw-vector payload for DRAM, or the submitted 4 KiB
read payload (raw + extension pages, deduplicated per batch) for NVMe and HBF.
It is undefined for fully resident VRAM. Hardware-bus counters are not used.

Open-load GB/s is the arithmetic mean of the two trial rates, like reported QPS.
The 30M NVMe row uses the explicitly failed light-load point. hbf_active_gbs
uses the isolated, contiguous held-out sweep and divides its page bytes by
simulated media service time only. Its denominator differs from the load trial.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

FIGURE = Path(__file__).resolve().parent / "figure"
EVIDENCE = FIGURE.parents[3] / "build/laion-ivf/strict256"
PAGE_BYTES = 4096
RAW_BYTES = 512 * 2
TOP_R = 256
EXT_USED_BYTES = 460
HOT_ROWS = 6_500_000
EVAL_COUNT = 1024
CALIBRATION_COUNT = 256


def group_counts(labels, shortlist, batch):
    """Build deterministic counters for every aligned batch available to trial()."""
    counts = []
    for begin in range(0, EVAL_COUNT, batch):
        final = labels[begin:begin + batch]
        raw_pages = np.unique(final // 4).size
        cold = shortlist[begin:begin + batch]
        cold = cold[cold >= HOT_ROWS]
        counts.append((raw_pages, np.unique(cold // 8).size, cold.size))
    return np.asarray(counts, dtype=np.int64)


def retained_selection(rate, batch, seed, duration, observed):
    """Mirror load.trial's RNG draws and warmup cut; check both against its log."""
    groups = max(40, round(rate * duration / batch))
    rng = np.random.default_rng(seed)
    timestamps = np.cumsum(rng.exponential(1000 / rate, (groups, batch))).reshape(-1, batch)
    selection = rng.integers(0, EVAL_COUNT // batch, groups)[groups // 5:]
    elapsed_ms = timestamps[-1, -1] - timestamps[groups // 5 - 1, -1]
    assert selection.size * batch == observed["n"]
    assert np.isclose(observed["realized_offered_qps"], observed["n"] * 1000 / elapsed_ms)
    return selection


def metrics(mode, point, seeds, duration, counts, sample):
    batch = point["b"]
    paged = mode not in ("dram", "vram-exact")
    simulated = mode.startswith("hbf")
    if paged:
        np.testing.assert_allclose(counts.mean(axis=0)[:2] / batch,
                                   [sample["pages"], sample["code_pages"]])
    trials = []
    for seed, trial in zip(seeds, point["trials"], strict=True):
        sel = retained_selection(point["rate"], batch, seed, duration, trial)
        raw_pages, code_pages, cold_rows = counts[sel].sum(axis=0) / trial["n"]
        qps = trial["completed_qps"]
        raw_useful = TOP_R * RAW_BYTES
        ext_useful = cold_rows * EXT_USED_BYTES
        data = dict(
            completed_qps=qps, mean_ms=trial["lat_ms"],
            rerank_useful_gbs=raw_useful * qps / 1e9,
            cold_extension_useful_gbs=ext_useful * qps / 1e9,
            workload_useful_gbs=(raw_useful + ext_useful) * qps / 1e9,
        )
        if paged:
            data.update(raw_pages_per_query=raw_pages, code_pages_per_query=code_pages,
                        cold_ext_uses_per_query=cold_rows)
        if mode != "vram-exact":
            raw_path = raw_pages * PAGE_BYTES if paged else raw_useful
            code_path = code_pages * PAGE_BYTES
            data.update(raw_path_gbs=raw_path * qps / 1e9,
                        code_path_gbs=code_path * qps / 1e9,
                        path_read_gbs=(raw_path + code_path) * qps / 1e9)
        trials.append(data)
    result = {key: np.mean([t[key] for t in trials]) for key in trials[0]}
    result.update(batch=batch, offered_qps=point["rate"], recall_at_10=sample["recall"])
    if simulated:
        page_bytes = batch * (sample["pages"] + sample["code_pages"]) * PAGE_BYTES
        result["hbf_active_gbs"] = page_bytes / (sample["media_ms"] * 1e6)
    return result


def collect(evidence, scale_csv):
    with scale_csv.open(newline="") as source:
        rows = list(csv.DictReader(source))
    output = []
    for row in rows:
        size, mode = int(row["millions"]), row["system"]
        base = dict(millions=size, system=mode, status=row["status"])
        output.append(base)
        if row["status"].endswith("capacity"):
            continue
        load = json.loads((evidence / f"{size}m.{mode}.load.json").read_text())
        if load["best"]:
            point, seeds, duration = load["best"], (12933, 84519), 8.
            base["measurement_point"] = "qualified confirmation"
            assert point == load["confirmation"][-1] and point["passed"]
        else:
            point, seeds, duration = load["light_load"], (7017, 25017), 3.
            base["measurement_point"] = "failed light-load diagnostic"
            assert not point["passed"]
        batch = point["b"]
        sample = json.loads((evidence / f"{size}m.{mode}.{batch}.json").read_text())
        if size == 30:
            k, p = json.loads((evidence / "30m.spillcal.json").read_text())["selected"]
            prefix = evidence / f"30m.p{p}.k{k}"
            shortlist = np.load(f"{prefix}.short.npy", mmap_mode="r")[CALIBRATION_COUNT:]
            final = f"{prefix}.final.npz"
        else:
            shortlist = np.empty((EVAL_COUNT, 0), dtype=np.int64)
            final = evidence / f"{size}m.p{sample['p']}.shared.npz"
        with np.load(final) as trace:
            ids = trace["ids"][CALIBRATION_COUNT:]
        assert ids.shape == (EVAL_COUNT, TOP_R)
        counts = group_counts(ids, shortlist, batch)
        base.update(metrics(mode, point, seeds, duration, counts, sample))
        if load["best"]:
            assert np.isclose(base["completed_qps"], float(row["completed_qps"]))
            assert np.isclose(base["mean_ms"], float(row["mean_ms"]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--scale-csv", type=Path, default=FIGURE / "scale.csv")
    parser.add_argument("--output", type=Path, default=FIGURE / "bandwidth.csv")
    args = parser.parse_args()
    data = collect(args.evidence, args.scale_csv)
    fields = list(dict.fromkeys(key for row in data for key in row))
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(data)
