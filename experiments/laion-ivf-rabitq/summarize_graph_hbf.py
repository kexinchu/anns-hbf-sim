"""Summarize the matched-recall 12-cell LAION matrix."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = []
    for batch in (1, 32, 256, 4096):
        for arm in ("graph-exact", "graph-rabitq", "ivf"):
            suffix = "-blocksort256" if arm == "ivf" else ""
            stem = f"{arm}-b{batch}-i28-p40-s0-n4096{suffix}"
            result = json.loads((args.out / f"{stem}.json").read_text())
            stages = result["batches"]
            assert result["batch"] == batch and result["count"] == 4096
            assert result["reduced_eventlab_model"] and len(stages) * batch == result["count"]
            keys = ("search_ps", "media_ps", "exact_ps", "proxy_ps")
            clocks = np.array([[stage[k] for k in keys] for stage in stages]) / 1e9
            latency = clocks[:, :3].sum(axis=1)
            query_count = result["count"]
            counts = {key: sum(stage[key] for stage in stages)
                      for key in ("refs", "pages", "senses", "repeat")}
            rows.append(dict(
                batch=batch, arm=arm, batches=len(latency), queries=query_count,
                recall_at_10=result["recall_at_10"],
                p50_ms=float(np.median(latency)),
                p99_ms=float(np.quantile(latency, 0.99)) if len(latency) > 1 else None,
                closed_loop_qps=float(query_count * 1000 / latency.sum()),
                gpu_query_and_search_mean_ms=float(clocks[:, 0].mean()),
                hbf_mean_ms=float(clocks[:, 1].mean()),
                gpu_exact_mean_ms=float(clocks[:, 2].mean()),
                pcie_proxy_mean_ms=float(clocks[:, 3].mean()),
                hbf_share=float(clocks[:, 1].sum() / latency.sum()),
                **{f"{key}_per_query": value / query_count for key, value in counts.items()},
                logical_index_bytes=result["index_bytes"],
                payload_buffer_bytes=result["payload_buffer_bytes"],
                result_file=stem + ".json",
            ))
    (args.out / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (args.out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['batch']:4} {row['arm']:13} "
              f"{row['p50_ms']:9.3f} {row['closed_loop_qps']:8.0f} "
              f"{row['recall_at_10'] * 100:7.3f}% {row['hbf_share'] * 100:6.1f}%")


if __name__ == "__main__":
    main()
