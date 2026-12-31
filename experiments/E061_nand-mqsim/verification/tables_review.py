"""Cross-check both teams' tables after the independent ledger is finalized."""
import csv
import json
from math import isclose
from pathlib import Path
from ledger_review import HERE, N, ROOT, read, sha, verified


def table(path, keys):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = {tuple(row[k] for k in keys): row for row in rows}
    assert len(out) == len(rows)
    return out


def close(row, key, expected):
    if isinstance(expected, bool):
        assert row[key] == str(expected), (key, row[key], expected)
    else:
        assert isclose(float(row[key]), expected, rel_tol=1e-13, abs_tol=1e-12), (key, row[key], expected)


def review():
    source = read(HERE / "matrix-001.json")
    run = ROOT / source["run"]
    verified(run / "run.json", source["manifest_sha256"])
    agg = HERE.parent / "analysis" / run.name / "summary.csv"
    detail = agg.with_name("windows.csv")
    a = HERE.parent / "implementation/media-001.csv"
    summary = table(agg, ("case",))
    media = table(a, ("case",))
    windows = table(detail, ("case", "rep"))
    assert len(summary) == len(media) == len(source["models"]) == 15 and len(windows) == 30
    for key, model in source["models"].items():
        pair = model["windows"]
        s = summary[key,]
        actor = media[key,]
        for name, value in dict(mean_ms=sum(w["mean_ms"] for w in pair)/2,
                                peak_batch_ms=max(w["p99_ms"] for w in pair),
                                passes_39k=model["both_39000"], passes_38k=model["both_38000"]).items():
            close(s, name, value)
        for row in (s, actor):
            close(row, "pooled_qps", model["pooled_qps"])
            close(row, "returned_TBps" if row is s else "return_TBps",
                  model["pooled_qps"]*N*4096/(1024*1e12))
        for r, w in enumerate(pair):
            for row in (s, actor):
                close(row, f"r{r}_qps", w["qps"])
            close(actor, f"r{r}_mean_batch_ms", w["mean_ms"])
            d = windows[key, str(r)]
            for field, expected in dict(wall_ticks=w["ticks"], qps=w["qps"],
                                        mean_ms=w["mean_ms"], max_ms=w["p99_ms"],
                                        returned_TBps=w["returned_TBps"], passes_39k=w["reaches_39000"],
                                        passes_38k=w["reaches_38000"], mean_le_10ms=w["meets_10ms"]).items():
                close(d, field, expected)
            raw = run / "raw" / f"{key}-r{r}"
            verified(raw / "groups.csv", d["groups_sha256"])
            verified(raw / "stats.json", d["stats_sha256"])
    return dict(windows=len(windows), pairs=len(summary), sha256={f.name:sha(f) for f in (agg, detail, a)})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    print(json.dumps(review(), indent=2))
