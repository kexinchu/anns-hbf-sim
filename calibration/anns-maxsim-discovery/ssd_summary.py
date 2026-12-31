"""Summarize paired wall-time measurements, with the query as the sampling unit."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def summarize(path):
    record = json.loads(path.read_text())
    rows = defaultdict(lambda: defaultdict(list))
    for run in record["trials"]:
        rows[run.get("layout", "packed"), run["mode"], run["workers"]][run["q"]].append(run)
    qids = record["selected"]
    draws = np.random.default_rng(71205).integers(len(qids), size=(10000, len(qids)))
    arms, times, hits = {}, {}, {}
    for (layout, mode, workers), data in rows.items():
        assert set(data) == set(qids)
        key = f"{layout}/{mode}/{workers}"
        first = [data[q][0] for q in qids]
        for r in first:
            assert all(t["top10"] == r["top10"] and t["stages"] == r["stages"] for t in data[r["q"]])
        costs = np.array([np.sum(list(r["stages"].values()), axis=0) for r in first])
        metrics = {}
        for field in ("total_ms", "fetch_ms", "route_ms"):
            x = np.array([np.median([r[field] for r in data[q]]) for q in qids])
            metrics[field] = dict(p50=float(np.median(x)), p95=float(np.quantile(x, .95)))
            if field == "total_ms":
                times[key] = x
        hits[key] = np.array([r["hits"] for r in first])
        arms[key] = dict(hits=int(hits[key].sum()), per_query_costs=costs.mean(axis=0).tolist(),
                         time=metrics)
    paired = {}
    for name in arms:
        workers = name.rsplit("/", 1)[1]
        common = f"packed/packed_cell_384/{workers}"
        delta = times[common] - times[name]
        score_delta = 10 * (hits[common] - hits[name])
        paired[name] = dict(mean_time_delta_ms=float(delta.mean()),
                            time_ci95_ms=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                            recall_delta_pp=float(score_delta.mean()),
                            recall_ci95_pp=np.quantile(score_delta[draws].mean(axis=1), [.025, .975]).tolist())
    return dict(query_count=len(qids), executions=len(record["trials"]), arms=arms, common_minus_arm=paired)


if __name__ == "__main__":
    report = {stem: summarize(HERE / (stem + ".json")) for stem in ("ssd_search", "ssd_both_layouts")}
    report["metrics"] = ("First take the median repetition per query, then quantiles across queries. "
                         "Each comparison subtracts matched query values from packed/common-384. "
                         "Costs are unique 4 KiB pages, contiguous runs, pread calls up to 128 KiB, and token dots.")
    (HERE / "ssd_summary.json").write_text(json.dumps(report, indent=2) + "\n")
