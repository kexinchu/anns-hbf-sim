"""Compare the measured implementations at common tier and rerank payload rates.

The unit MB/s is decimal. The tier operand is the compact logical vector payload
read from DRAM, or submitted 4 KiB raw-vector and cold-extension bytes on flash.
For CPU scoring, tier bytes stay in the host. They are not PCIe or DRAM hardware
counter bytes. The common useful operand is exactly 256 FP16 vectors per answer
for every implementation. The trace and FCFS scheduling are shared with
matched_bandwidth.py. Replaying measured hot service samples does not reproduce
load-dependent frequency, SSD wakeups or other unrecorded online interference.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matched_bandwidth import (
    CONFIRM_SEEDS, MATCHED_MBPS, MODES, SAMPLES, TRAIN_SEED, USEFUL_BYTES,
    USEFUL_MBPS, Sample, collect, replay, samples, valid,
)

OUT = Path(__file__).parent / "figure" / "strong_matched.csv"
DRAM_DIR = Path("build/strongdram")
NVME_DIR = Path("build/strongnvme")
TRAFFIC = "matched tier payload"
USEFUL = "matched useful rerank"
TOLERANCE = 0.002


@dataclass
class Choice:
    variant: str
    sample: Sample
    source: str


def eligible(variant, file, batch, times, tier_bytes, recall, peak):
    times = np.asarray(times, dtype=float)
    tier_bytes = np.asarray(tier_bytes, dtype=float)
    assert times.shape == tier_bytes.shape == (1024 // batch,), file
    assert np.all(np.isfinite(times) & (times > 0)), file
    assert np.all(np.isfinite(tier_bytes) & (tier_bytes >= 0)), file
    if peak <= 7 and recall >= .95:
        return Choice(variant, Sample(batch, times, tier_bytes, recall), str(file))
    return None


def dram_choices(size):
    choices = []
    for path in ("cpu", "gather", "mapped"):
        files = sorted(DRAM_DIR.glob(f"{size}m.{path}.[0-9]*.json"))
        if files or path != "mapped":
            batches = {int(f.name.split(".")[2]) for f in files}
            if batches != {1, 2, 4, 8, 16, 32, 64, 128}:
                raise RuntimeError(f"Incomplete DRAM service sweep: {size}M {path}")
        for f in files:
            s = json.loads(f.read_text())
            b = s["b"]
            tier = np.full(1024 // b, USEFUL_BYTES * b)
            choice = eligible(path, f, b, s["times"], tier, s["recall"], s["peak"])
            if choice:
                choices.append(choice)
    return choices


def nvme_choices(size, ids, short):
    choices = []
    medium = json.loads((NVME_DIR / "medium.json").read_text())
    assert medium["medium"] == "ZHITAI Ti600 1TB" and medium["direct_io"]
    for variant, directory in (("GPU score", NVME_DIR), ("CPU score", NVME_DIR / "cpu")):
        files = sorted(directory.glob(f"{size}m.b*.service.json"))
        if {int(f.name.split(".")[1][1:]) for f in files} != {1, 2, 4, 8}:
            raise RuntimeError(f"Incomplete {variant} ZHITAI NVMe service sweep at {size}M")
        for f in files:
            s = json.loads(f.read_text())
            batch = s["b"]
            raw = np.asarray(s["raw_bytes"])
            code = np.asarray(s["code_bytes"])
            expected = [4096 * np.unique(group // 4).size for group in ids.reshape(-1, batch * 256)]
            np.testing.assert_array_equal(raw, expected, err_msg=str(f))
            if short is None:
                assert np.all(code == 0)
            else:
                expected = [4096 * np.unique(group[group >= 6_500_000] // 8).size
                            for group in short.reshape(len(raw), -1)]
                np.testing.assert_array_equal(code, expected, err_msg=str(f))
            choice = eligible(f"ZHITAI / rolling native AIO / {variant}", f, batch, s["ms"],
                              raw + code, s["recall"], s["peak"])
            if choice:
                choices.append(choice)
    return choices


def scenario(choices, setting, target):
    common = dict(scenario=setting, target_MBps=target)
    if not choices:
        return dict(**common, status="capacity exceeded")
    if setting == TRAFFIC and all(not c.sample.tier_bytes.any() for c in choices):
        return dict(**common, status="zero external reads", achieved_tier_MBps=0)
    kwargs = (dict(target_mbps=target) if setting == TRAFFIC
              else dict(rate=target * 1e6 / USEFUL_BYTES))
    def simulate(choice, seed):
        return replay(choice.sample, choice.sample.service_ms, seed, **kwargs)
    def rank(choice):
        r = simulate(choice, TRAIN_SEED)
        return (not r["stable"], r["mean_ms"], choice.variant, choice.sample.batch)
    chosen = min(choices, key=rank)
    trials = [simulate(chosen, seed) for seed in CONFIRM_SEEDS]
    actual = [t["actual_mbps"] if setting == TRAFFIC else t["qps"] * USEFUL_BYTES / 1e6
              for t in trials]
    matched = all(abs(v / target - 1) <= TOLERANCE for v in actual)
    stable = all(t["stable"] for t in trials)
    if not stable:
        status = "overloaded; finite-trace latency"
    elif not matched:
        status = "requested bandwidth missed"
    elif not all(valid(t) for t in trials):
        status = "mean latency exceeded"
    else:
        status = "qualified"
    result = collect(trials, chosen.sample.batch, chosen.sample.recall, status)
    return dict(**common, **result, variant=chosen.variant, matched=matched, stable=stable,
                min_seed_matched_MBps=min(actual), max_seed_matched_MBps=max(actual),
                source=chosen.source)


def main():
    rows = []
    for size, probes in ((1, 20), (10, 200), (30, 480)):
        name = f"{size}m.p{probes}.shared.npz" if size < 30 else "30m.p480.k512.final.npz"
        with np.load(SAMPLES / name) as f:
            ids = f["ids"][256:]
        short = np.load(SAMPLES / "30m.p480.k512.short.npy")[256:] if size == 30 else None
        for mode in MODES:
            if mode == "dram":
                options = dram_choices(size) if size < 30 else []
                if size < 30 and not options:
                    raise RuntimeError(f"Strong DRAM service measurements missing at {size}M")
            elif mode == "nvme":
                options = nvme_choices(size, ids, short)
                if not options:
                    raise RuntimeError(f"Strong NVMe service measurements missing at {size}M")
            else:
                options = [Choice(mode, sample, str(SAMPLES / f"{size}m.{mode}.{sample.batch}.json"))
                           for sample in samples(size, mode, ids, short)]
            for kind, target in ((TRAFFIC, MATCHED_MBPS), (TRAFFIC, 250.0), (USEFUL, USEFUL_MBPS)):
                rows.append(dict(millions=size, system=mode, **scenario(options, kind, target)))
    with OUT.open("w", newline="") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
