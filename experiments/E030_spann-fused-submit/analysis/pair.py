"""Reduce randomized within-trial CUDA event pairs into signed per-batch differences."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def write(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.source/"summary.json").read_text())
    modes = ["old_span", "fused_span", "indexed_span"]
    assert summary["batches"] == 32 and summary["repeats"] == 7 and summary["modes"] == modes
    timings = {}
    with (args.source/"timing.csv").open() as source:
        for row in csv.DictReader(source):
            key = (int(row["j"]), int(row["trial"]), row["mode"])
            assert key not in timings
            timings[key] = float(row["device_us"])
    assert len(timings) == 32*7*len(modes)
    audits = {}
    with (args.source/"checks.csv").open() as source:
        for row in csv.DictReader(source):
            key = int(row["j"]), row["mode"]
            assert key not in audits
            audits[key] = {k:v for k,v in row.items() if k != "mode"}
    details, overview = [], []
    for mode in modes[1:]:
        deltas = []
        for batch in range(32):
            assert audits[batch, mode] == audits[batch, "old_span"]
            old = [timings[batch, t, "old_span"] for t in range(7)]
            new = [timings[batch, t, mode] for t in range(7)]
            delta = median([b-a for a,b in zip(old,new)])
            deltas.append(dict(batch=batch, path="span", delta_us=delta))
            details.append(dict(batch=batch, mode=mode, old_us=median(old), new_us=median(new),
                                delta_us=delta))
        name = mode.split("_")[0]
        write(args.out/f"deltas-{name}.csv", deltas)
        for rep in (0, 1, "both"):
            subset = [r for r in details if r["mode"]==mode and (rep=="both" or r["batch"]//16==rep)]
            overview.append(dict(mode=name, rep=rep, batches=len(subset),
                                 old_us=mean(r["old_us"] for r in subset),
                                 new_us=mean(r["new_us"] for r in subset),
                                 delta_us=mean(r["delta_us"] for r in subset),
                                 faster_batches=sum(r["delta_us"] < 0 for r in subset),
                                 extra_bytes=2*summary["fused_scratch_bytes"] +
                                     (summary["index_bytes"] if name=="indexed" else 0)))
    write(args.out/"paired-batches.csv", details)
    write(args.out/"overview.csv", overview)
    (args.out/"input.json").write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (args.source/"timing.csv", args.source/"checks.csv", args.source/"summary.json")},indent=2)+"\n")


if __name__=="__main__":
    main()
