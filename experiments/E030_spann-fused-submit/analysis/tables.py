"""Collect formal paired runs and the zero-fee diagnostic into an auditable table."""
import csv
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RUNS = EXP/"results"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    records = []
    for name in ("replay-fused","replay-indexed","confirm-fused","confirm-indexed","free-builder"):
        run = name+"-001"
        grid = rows(RUNS/run/"raw/passes.csv")
        base = {r["rep"]:r for r in grid if r["scenario"]=="baseline"}
        for row in grid:
            rep = row["rep"]
            baseline = base[rep]
            for field in ("queries","pages","useful_bytes","wire_bytes","scored","recall"):
                assert row[field] == baseline[field]
            records.append(dict(run=run, method="zero-fee diagnostic" if name=="free-builder" else name.split("-")[1],
                                rep=rep, scenario=row["scenario"],
                                gain_pct=(float(row["qps"])/float(baseline["qps"])-1)*100,
                                cycle_saved_us=(float(baseline["ms"])-float(row["ms"]))*64000/int(row["queries"]),
                                gib=float(row["memory_bytes"])/2**30,
                                **{k:row[k] for k in ("qps","useful_gbs","inflight_pct","useful_active_gbs",
                                                      "mean_ms","p99_ms","charged_delta_us","wait_us","contention_us",
                                                      "pages","wire_bytes","useful_bytes","scored","recall")}))
    with (EXP/"analysis/results.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)


if __name__=="__main__":
    main()
