"""Summarize unprofiled sweeps and Nsight GPU activities within the timed range."""
import argparse
import json
from pathlib import Path
import re
import sqlite3
import statistics as stats


def bench(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    timing = [r for r in rows if "qps" in r]
    assert timing and rows[-1]["fp64_rerank_match"]
    qps = [r["qps"] for r in timing]
    recall = [r["recall_at_10"] for r in timing]
    return dict(qps_median=stats.median(qps), qps_min=min(qps), qps_max=max(qps),
                recall_at_10_median=stats.median(recall), recall_at_10_min=min(recall),
                recall_at_10_max=max(recall), queries=timing[0]["queries"],
                repeats=len(timing), **rows[-2], **rows[-1])


def profile(path, phase="measured search sweep"):
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        start, end = db.execute(
            "select start,end from NVTX_EVENTS where text=?", (phase,)).fetchone()
        kernels = db.execute("""
            select s.value, count(*), sum(k.end-k.start)/1e6, min(k.dynamicSharedMemory),
                   max(k.dynamicSharedMemory)
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
            where k.start>=? and k.end<=? group by s.value order by 3 desc
            """, (start, end)).fetchall()
        copies = db.execute("""
            select copyKind, count(*), sum(bytes), sum(end-start)/1e6
            from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? group by copyKind
            """, (start, end)).fetchall()
        batches = db.execute("""
            select text,start,end from NVTX_EVENTS where start>=? and end<=?
            and text in ('query H2D','top10 D2H and synchronize') order by start
            """, (start, end)).fetchall()
    assert kernels and len(batches) % 2 == 0
    durations = []
    for entry, exit in zip(batches[::2], batches[1::2]):
        assert entry[0] == "query H2D" and exit[0] == "top10 D2H and synchronize"
        durations.append((exit[2] - entry[1]) / 1e6)
    return dict(wall_ms=(end - start) / 1e6,
                batch_median_ms=stats.median(durations) if durations else None,
                gpu_kernel_ms=sum(r[2] for r in kernels),
                kernels=[dict(name=n, calls=c, total_ms=t, dynamic_shared_bytes=[lo, hi])
                         for n, c, t, lo, hi in kernels],
                memcpy=[dict(kind=k, calls=c, bytes=b, total_ms=t) for k, c, b, t in copies])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    a = p.parse_args()
    result = dict(
        benchmark={f.stem: bench(f) for f in sorted(a.results.glob("*.jsonl"))
                   if re.fullmatch(r"b\d+-p\d+-r\d+", f.stem)},
        nsight={f.stem: profile(f) for f in sorted(a.results.glob("profile-*.sqlite"))},
        replay={f.parent.name: json.loads(f.read_text())
                for f in sorted(a.results.glob("replay-*/summary.json"))
                if re.fullmatch(r"replay-b\d+-p\d+-r\d+", f.parent.name)},
    )
    build = a.results / "index-build.sqlite"
    if build.exists():
        result["index_build"] = profile(build, "train and build IVF RaBitQ")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
