"""Run the service-distribution controls, then compare the same 128 queries by ID."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261212
ARMS = [(m, stacks, x, order) for m in ("ivf", "graph") for x in (0, 336)
        for stacks, order in ((1, "forward"), (2, "forward"), (1, "reverse"))]


def name(case):
    mode, stacks, threshold, order = case
    return f"{mode}-{order}-s{stacks}-x{threshold}"


def invoke(task):
    case, out = task
    mode, stacks, threshold, order = case
    cmd = [sys.executable, str(HERE / "replay.py"), mode, "--stacks", str(stacks),
           "--threshold", str(threshold), "--out", str(out)]
    if order == "reverse":
        cmd.append("--reverse")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    subprocess.run(cmd, env=env, check=True)


def quantiles(times):
    # Discrete sample quantiles; rank ceil(p*N) in one-based sorted order.
    return dict(zip(("p50", "p95", "p99", "max"), np.quantile(
        times, [.5, .95, .99, 1.], method="inverted_cdf").astype(int).tolist()))


def summarize(out):
    expected_order = np.random.default_rng(SEED).permutation(10000)[:128].tolist()
    result = {"sample": expected_order, "cases": {}, "paired": {}}
    for mode in ("ivf", "graph"):
        baseline_path = out / (name((mode, 1, 0, "forward")) + ".json")
        baseline = json.loads(baseline_path.read_text())["queries"]
        reference = {row["qid"]: row for row in baseline}
        elapsed = {}
        for case in [c for c in ARMS if c[0] == mode]:
            tag = name(case)
            data = json.loads((out / (tag + ".json")).read_text())
            rows = data["queries"]
            assert [r["qid"] for r in rows] == (expected_order if case[3] == "forward" else expected_order[::-1])
            for r in rows:
                ref = reference[r["qid"]]
                for key in ("qid", "answer", "official_hits", "pages", "payload_sha256"):
                    assert r[key] == ref[key]
                assert [g[::2] for g in r["frontier"]] == [g[::2] for g in ref["frontier"]]
            durations = {r["qid"]: r["duration_ps"] for r in rows}
            elapsed[case[1:]] = np.array([durations[q] for q in expected_order], dtype=np.int64)
            ordered = [r["duration_ps"] for r in rows]
            result["cases"][tag] = dict(sample_service_ps=quantiles(ordered),
                quartile_medians_ps=[quantiles(section)["p50"] for section in np.array_split(ordered, 4)],
                n_queries_with_background_at_start=sum(r["inflight_begin"] > 0 for r in rows),
                n_queries_with_completed_migrations=sum(r["commits"] > 0 for r in rows),
                refreshes_after_drain=data["ftl"]["refreshes"], foreground_pages=sum(r["pages"] for r in rows),
                recall_at_10=sum(r["official_hits"] for r in rows)/1280,
                drain_after_last_query_ps=data["drained_ps"]-data["query_end_ps"],
                max_physical_senses_per_epoch=data["physical"]["peak_per_erase_epoch"],
                total_physical_demand_senses=data["physical"]["demand_senses"],
                total_physical_copy_senses=data["physical"]["copy_senses"],
                slowest_five=sorted(durations, key=durations.get, reverse=True)[:5])
        for x in (0, 336):
            forward = elapsed[1,x,"forward"]
            for control, other in (("reverse", elapsed[1,x,"reverse"]),
                                   ("two_hbm_stacks", elapsed[2,x,"forward"])):
                delta = other - forward
                result["paired"][f"{mode}-x{x}-{control}_minus_forward_one_stack"] = dict(
                    delta_ps=quantiles(delta), min_delta_ps=int(min(delta)), faster=int((delta < 0).sum()),
                    equal=int((delta == 0).sum()), slower=int((delta > 0).sum()),
                    absolute_delta_gt_1ms=int((abs(delta) > 1_000_000_000).sum()),
                    worst_increase_qid=expected_order[int(np.argmax(delta))],
                    worst_decrease_qid=expected_order[int(np.argmin(delta))])
        for stacks, order in ((1, "forward"), (2, "forward"), (1, "reverse")):
            delta = elapsed[stacks,336,order] - elapsed[stacks,0,order]
            result["paired"][f"{mode}-{order}-s{stacks}-x336_minus_x0"] = dict(
                delta_ps=quantiles(delta), min_delta_ps=int(delta.min()), faster=int((delta<0).sum()),
                equal=int((delta==0).sum()), slower=int((delta>0).sum()),
                absolute_delta_gt_1ms=int((abs(delta)>1_000_000_000).sum()))
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--reuse-checked", action="store_true",
                   help="Re-use complete arms after the independent frontier and payload audit.")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        cases = ARMS
        if args.reuse_checked:
            subprocess.run([sys.executable, str(HERE / "check.py"), "--out", str(args.out), "--available"],
                           check=True)
            checked = json.loads((args.out / "independent.json").read_text())["per_run"]
            cases = [c for c in ARMS if name(c) not in checked]
        # Start the slower graph arms first. Each process owns a fresh service.
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            list(executor.map(invoke, [(c, args.out) for c in reversed(cases)]))
    summarize(args.out)
