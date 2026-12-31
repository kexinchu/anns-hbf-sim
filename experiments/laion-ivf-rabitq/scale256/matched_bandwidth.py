"""Reproduce matched tier-traffic and capped tier-throughput queue replays.

Run from the repository root with .venv/bin/python. Input service samples
are ordered by the same batches as the frozen labels in the strict256 experiment.
"""
import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SAMPLES = Path("build/laion-ivf/strict256")
RESULT = Path(__file__).parent / "figure" / "matched_bandwidth.csv"
MODES = ("vram-exact", "dram", "nvme", "hbf-256", "hbf-feedback-all")
TRAIN_SEED = 20827
CONFIRM_SEEDS = (42019, 63587)
TARGET_MS = 10.0
MATCHED_MBPS = 80.0
USEFUL_MBPS = 20.0
USEFUL_BYTES = 256 * 1024
CAPS_MBPS = (250.0, 1000.0)


@dataclass
class Sample:
    batch: int
    service_ms: np.ndarray
    tier_bytes: np.ndarray
    recall: float


def samples(size, mode, ids, short):
    result = []
    for file in sorted(SAMPLES.glob(f"{size}m.{mode}.[0-9]*.json")):
        record = json.loads(file.read_text())
        batch = record["b"]
        if record["recall"] < .95 or record["peak"] > 7:
            continue
        services = np.asarray(record["times"])
        if mode == "vram-exact":
            counts = np.zeros(len(services))
        elif mode == "dram":
            counts = np.full(len(services), batch * 256 * 1024)
        else:
            raw = [len(np.unique(group // 4)) for group in ids.reshape(-1, batch * 256)]
            code = np.zeros(len(raw))
            if short is not None:
                code = np.array([
                    len(np.unique(group[group >= 6_500_000] // 8))
                    for group in short.reshape(-1, batch * short.shape[1])
                ])
            assert np.isclose(np.mean(raw) / batch, record["pages"])
            assert np.isclose(np.mean(code) / batch, record["code_pages"])
            counts = (np.asarray(raw) + code) * 4096
        assert services.shape == counts.shape and np.all(services > 0)
        result.append(Sample(batch, services, counts, record["recall"]))
    return result


@lru_cache(maxsize=32)
def trace(batch, seed):
    rng = np.random.default_rng(seed)
    groups = max(4096, 65536 // batch)
    gaps = rng.exponential(1.0, (groups, batch))
    positions = rng.integers(0, 1024 // batch, size=groups)
    cum = gaps.cumsum(axis=1)
    fill = cum[:, -1] - cum.mean(axis=1)
    return np.cumsum(cum[:, -1]), fill, positions


def replay(sample, service, seed, rate=None, target_mbps=None):
    """Full batch FCFS with Poisson gaps normalized to the run's offered rate."""
    batch = sample.batch
    arrival, fill, index = trace(batch, seed)
    trim = len(index) // 5
    keep = slice(trim, None)
    byte_count = sample.tier_bytes[index[keep]].sum()
    query_count = (len(index) - trim) * batch
    if target_mbps is not None:
        rate = target_mbps * 1e6 * query_count / byte_count
    duration = query_count * 1000 / rate
    spacing = duration / (arrival[-1] - arrival[trim - 1])
    arrivals = arrival * spacing
    work = service[index]
    total = np.cumsum(work)
    done = total + np.maximum.accumulate(arrivals - (total - work))
    latency = (done - arrivals + fill * spacing)[keep]
    elapsed = done[-1] - arrivals[trim - 1]
    qps = query_count * 1000 / elapsed
    return {
        "qps": qps, "actual_mbps": byte_count / (1000 * elapsed),
        "mean_ms": latency.mean(), "second_half_ms": latency[len(latency) // 2:].mean(),
        "offered": rate, "stable": qps >= .975 * rate and work[keep].sum() < duration,
    }


def valid(row):
    return row["stable"] and max(row["mean_ms"], row["second_half_ms"]) <= TARGET_MS


def collect(trials, batch, recall, status):
    return {
        "batch": batch, "recall_at_10": recall, "status": status,
        "offered_qps": np.mean([r["offered"] for r in trials]),
        "completed_qps": np.mean([r["qps"] for r in trials]),
        "achieved_tier_MBps": np.mean([r["actual_mbps"] for r in trials]),
        "achieved_useful_MBps": np.mean([r["qps"] for r in trials]) * USEFUL_BYTES / 1e6,
        "mean_ms": np.mean([r["mean_ms"] for r in trials]),
        "max_seed_mean_ms": max(r["mean_ms"] for r in trials),
    }


def matched(group):
    if not group[0].tier_bytes.any():
        return {"status": "zero external reads", "achieved_tier_MBps": 0}
    # At equal bytes/s, pick the minimum mean latency on the tuning trace.
    fastest = min(group, key=lambda s: replay(
        s, s.service_ms, TRAIN_SEED, target_mbps=MATCHED_MBPS)["mean_ms"])
    checks = [replay(fastest, fastest.service_ms, seed, target_mbps=MATCHED_MBPS)
              for seed in CONFIRM_SEEDS]
    status = "qualified" if all(valid(r) for r in checks) else "latency or stability gate missed"
    row = collect(checks, fastest.batch, fastest.recall, status)
    assert abs(row["achieved_tier_MBps"] / MATCHED_MBPS - 1) < .002
    return row


def matched_useful(group):
    offered = USEFUL_MBPS * 1e6 / USEFUL_BYTES
    fastest = min(group, key=lambda s: replay(
        s, s.service_ms, TRAIN_SEED, rate=offered)["mean_ms"])
    checks = [replay(fastest, fastest.service_ms, seed, rate=offered)
              for seed in CONFIRM_SEEDS]
    status = "qualified" if all(valid(r) for r in checks) else "latency or stability gate missed"
    return collect(checks, fastest.batch, fastest.recall, status)


def max_load(group, cap):
    choices = []
    for sample in group:
        service = sample.service_ms
        if cap is not None:
            # Aggregate completion pacing. Any slower native service is retained.
            service = np.maximum(service, sample.tier_bytes / (cap * 1000))
        if np.mean(service) >= TARGET_MS:
            continue
        capacity = sample.batch * 1000 / np.mean(service)
        for factor in np.arange(.99, .009, -.01):
            rate = factor * capacity
            r = replay(sample, service, TRAIN_SEED, rate=rate)
            if valid(r):
                choices.append((rate, sample, service))
                break
    # Highest tuned operating point is independently replayed on two new traces;
    # rates that miss the latency target are backed off by 2% before retrying.
    for _ in range(100):
        if not choices:
            break
        choices.sort(key=lambda item: item[0])
        rate, sample, service = choices.pop()
        checks = [replay(sample, service, seed, rate=rate) for seed in CONFIRM_SEEDS]
        if all(valid(r) for r in checks):
            row = collect(checks, sample.batch, sample.recall, "qualified")
            if cap is not None:
                assert row["achieved_tier_MBps"] <= cap * 1.001
            return row
        rate *= .98
        fill_ms = 500 * (sample.batch - 1) / rate
        if fill_ms + np.mean(service) < TARGET_MS:
            choices.append((rate, sample, service))
    one = next(s for s in group if s.batch == 1)
    times = one.service_ms if cap is None else np.maximum(one.service_ms, one.tier_bytes / (1000 * cap))
    return {"status": "no qualifying rate tested", "recall_at_10": one.recall,
            "unloaded_batch1_service_ms": np.mean(times)}


def main():
    rows = []
    for size, nprobe in [(1, 20), (10, 200), (30, 480)]:
        file = f"{size}m.p{nprobe}.shared.npz" if size < 30 else "30m.p480.k512.final.npz"
        with np.load(SAMPLES / file) as frozen:
            ids = frozen["ids"][256:]
        short = np.load(SAMPLES / "30m.p480.k512.short.npy")[256:] if size == 30 else None
        for mode in MODES:
            group = samples(size, mode, ids, short)
            for scenario, value in [
                ("unshaped replay", None), *(("aggregate cap", cap) for cap in CAPS_MBPS),
                ("matched achieved rate", MATCHED_MBPS),
                ("matched useful rerank", USEFUL_MBPS),
            ]:
                if not group:
                    assert (mode == "vram-exact" and size >= 10) or (mode == "dram" and size == 30)
                    result = {"status": "capacity exceeded"}
                elif scenario == "matched useful rerank":
                    result = matched_useful(group)
                elif scenario == "matched achieved rate":
                    result = matched(group)
                else:
                    result = max_load(group, value)
                rows.append({"millions": size, "system": mode, "scenario": scenario,
                             "target_MBps": value, **result})
    with RESULT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
