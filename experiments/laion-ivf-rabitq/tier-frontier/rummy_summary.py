"""Verify the returned IDs and assemble the 1024-query RUMMY-style sweep."""

import csv
from pathlib import Path
import numpy as np

OUT = Path("build/tier-frontier/rummy")
WORK = Path("build/laion-ivf/scale/data")


def summarize():
    rows = []
    for path in sorted(OUT.glob("*m.p*.n1024.csv")):
        with path.open() as fd:
            row = next(csv.DictReader(fd))
        size = int(row["size_m"])
        truth = np.load(WORK / f"{size}m.gt.npy")[256:1280, :10]
        with np.load(path.with_suffix(".npz")) as f:
            answers = f["answers"]
            batches = f["batches"]
            n = len(answers)
            assert n == 1024 and all(len(set(a)) == 10 for a in answers)
            exact_hits = (answers[:, :, None] == truth[:, None, :]).any(1).sum(1)
            assert np.array_equal(exact_hits.reshape(-1, 4).sum(1), batches[:, 6])
            assert np.all(batches[:, 6] == batches[:, 7]), (
                "inspect routing-vs-actual differences"
            )
            assert np.isclose(float(row["recall"]), exact_hits.mean() / 10)
            assert np.isclose(float(row["qps"]), 1000 * n / batches[:, 3].sum())
            serial = batches[:, 1] + batches[:, 2]
            # Resample complete query batches to preserve the original sharing pattern.
            samples = np.random.default_rng(20261216).integers(
                0, len(batches), (1000, len(batches))
            )
            qps_samples = 4000 / batches[samples, 3].mean(axis=1)
            qps_low, qps_high = np.percentile(qps_samples, [2.5, 97.5])
            row.update(
                serial_qps=1000 * n / serial.sum(),
                io_sum_ms=batches[:, 2].mean(),
                pre_ms=f["pre_ms"].mean(),
                post_ms=f["post_ms"].mean(),
                gpu_scan_ms=f["compute_ms"].sum() / len(batches),
                qps_batch_bootstrap_low=qps_low,
                qps_batch_bootstrap_high=qps_high,
            )
        rows.append(row)
    rows.sort(key=lambda row: (int(row["size_m"]), int(row["nprobe"])))
    tmp = OUT / "rummy.tmp.csv"
    with tmp.open("w") as fd:
        writer = csv.DictWriter(fd, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUT / "rummy.csv")


if __name__ == "__main__":
    summarize()
