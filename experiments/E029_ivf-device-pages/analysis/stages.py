"""Summarize the measured and modeled critical path of a serial four-query batch."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def summarize(rows):
    def avg(field):
        return mean(float(r[field]) for r in rows)

    media = avg("active_ticks") / 3000
    cycle = avg("service_ticks") / 3000
    plan = avg("plan_code_us") + avg("plan_raw_us")
    proxy = avg("proxy_code_us") + avg("proxy_raw_us")
    work = avg("scan_us") + plan + avg("refine_us") + avg("rank_us") + avg("wall_tail_us")
    if abs(work + media - cycle) > 0.001:
        raise ValueError("stage times do not reconstruct the service time")
    return dict(
        batches=len(rows), scan_us=avg("scan_us"), code_plan_us=avg("plan_code_us"),
        raw_plan_us=avg("plan_raw_us"), plan_total_us=plan, refine_us=avg("refine_us"),
        rank_us=avg("rank_us"), wall_tail_us=avg("wall_tail_us"), proxy_us=proxy,
        media_us=media, cycle_us=cycle, scan_pct=100*avg("scan_us")/cycle,
        plan_pct=100*plan/cycle, max_qps_gain_if_media_free_pct=100*media/(cycle-media),
        qps_with_proxy_also_charged=avg("nq")*1e6/(cycle+proxy),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    batches = read(args.live / "batches.csv")
    replay = read(args.replay / "replay_batches.csv")
    by_index = {int(row["trace_index"]): row for row in replay}
    if len(batches) != len(by_index) or len(by_index) != len(replay):
        raise ValueError("incomplete traces")
    grouped = defaultdict(list)
    for row in batches:
        model = by_index[int(row["trace_index"])]
        if any(row[k] != model[k] for k in ("pass", "batch", "policy", "nq")):
            raise ValueError("unpaired batch")
        for subset in (row["pass"], "all"):
            grouped[row["policy"], subset].append({**row, **model})
    with args.output.open("w") as stream:
        writer = None
        for (policy, subset), rows in sorted(grouped.items()):
            result = {"policy": policy, "pass": subset, **summarize(rows)}
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=result)
                writer.writeheader()
            writer.writerow(result)


if __name__ == "__main__":
    main()
