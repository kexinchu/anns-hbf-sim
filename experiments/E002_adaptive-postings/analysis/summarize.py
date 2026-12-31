"""Aggregate whole-query, repeated paired prefix decisions in the immutable trace."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path("experiments/E002_adaptive-postings")
CFG = json.loads((HERE / "configs/preregistered.json").read_text())
B = CFG["batch"]


def write(path, records):
    with path.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def aggregate(raw, width, trained):
    data = np.load(raw / f"p{width}.npz")
    first = np.stack([data[f"first_{rep}"] for rep in range(2)])
    for name in [k[:-5] for k in data if k.endswith("_hits")]:
        hits, depth, pages, total = [data[f"{name}_{col}"] for col in ("hits", "depth", "pages", "work")]
        np.testing.assert_array_equal(hits, (first <= depth[:, :, None]).sum(axis=2))
        assert np.all(pages <= total.reshape(2, -1, B).sum(2))
        if name.startswith("fixed_"):
            calibration = trained["fixed_recall"][int(name[6:])]
        elif name == "oracle":
            calibration = ""
        else:
            method, target = name.split("_")
            row = next(s for s in trained["settings"] if s["policy"] == method and s["target"] == float(target))
            calibration = row["calibration_recall"]
        yield dict(width=width, method=name, calibration_recall=calibration,
                   recall=hits.mean()/10, recall_run1=hits[0].mean()/10, recall_run2=hits[1].mean()/10,
                   pages_q=pages.mean()/B, pages_b4_p95=np.percentile(pages, 95),
                   additive_pages_q=total.mean(), mean_depth=depth.mean(),
                   p10_depth=np.percentile(depth,10), p90_depth=np.percentile(depth,90),
                   low_coverage_queries_pct=100*(hits < 8).mean())


def paired_bootstrap(raw, width, candidate, baseline):
    trace = np.load(raw / f"p{width}.npz")
    def batches(name, stat):
        values = trace[f"{name}_{stat}"].mean(0)
        if stat == "hits":
            return values.reshape(-1,B).mean(1)/10
        return values/B
    ca, ba = batches(candidate, "hits"), batches(baseline, "hits")
    cp, bp = batches(candidate, "pages"), batches(baseline, "pages")
    indices = np.random.default_rng(CFG["seed"]).integers(0,len(cp),(CFG["bootstrap_draws"],len(cp)))
    def ci(v):
        return np.quantile(v,[.025,.975]).tolist()
    return dict(width=width,candidate=candidate,baseline=baseline,
                recall_ci=ci(ca[indices].mean(1)),
                recall_diff_ci=ci((ca-ba)[indices].mean(1)),
                savings_ci=ci(1-cp[indices].sum(1)/bp[indices].sum(1)),
                more_physical_pages_batches=int(np.sum(cp > bp)),
                lower_recall_batches=int(np.sum(ca < ba)),
                worse_both=int(np.sum((ca < ba) & (cp > bp))))


def main(run):
    raw = HERE / "results" / run / "raw"
    out = HERE / "analysis" / run
    out.mkdir(exist_ok=True)
    settings = json.loads((raw / "frozen.json").read_text())
    all_rows, summary, intervals = [], [], []
    for width, model in settings.items():
        rows = list(aggregate(raw,int(width),model))
        fixed = next(r for r in rows if r["method"].startswith("fixed_")
                     and r["recall"] >= CFG["test_min_recall"])
        primary = f'price_{CFG["primary_calibration_recall"]:.3f}'
        for r in rows:
            r["savings"] = 1 - r["pages_q"]/fixed["pages_q"]
            r["passes"] = r["savings"] >= CFG["test_min_savings"] and r["recall"] >= CFG["test_min_recall"]
            if r["method"] in (fixed["method"],primary,"cap_0.953","oracle"):
                summary.append(r)
                print(width,r["method"],"coverage",round(r["recall"],6),
                      "pages",round(r["pages_q"],2),"savings",round(r["savings"],5))
        intervals.append(paired_bootstrap(raw,int(width),primary,fixed["method"]))
        all_rows.extend(rows)
    write(out / "frontier.csv",all_rows)
    write(out / "summary.csv",summary)
    (out / "bootstrap.json").write_text(json.dumps(intervals,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
