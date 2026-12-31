"""Read archived observations and emit derived checks. No simulator or GPU runs."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
CAL = ROOT / "calibration"
EXP = ROOT / "experiments"
E32 = EXP / "E032_ocp-bank-submit"
CONF = E32 / "results/replay-confirm-001/raw"
TICKS_MS = 3_000_000_000  # E031 clock.cpp, time values in ms
TARGET_QPS = 34_000       # E033 scenario, no claim of hardware attainability


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def select(table, **fields):
    return [r for r in table if all(r[k] == str(v) for k, v in fields.items())]


def one(table, **fields):
    (row,) = select(table, **fields)
    return row


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def clocks(cfg):
    batches = rows(CONF / "batches.csv")
    totals = rows(CONF / "passes.csv")
    result = {}
    batch_size = cfg["batch"]
    for mode in ("parallel", "fifo"):
        for grain in cfg["grains"]:
            arm = select(batches, bank_mode=mode, grain=grain)
            saved = one(totals, bank_mode=mode, grain=grain, rep="both")
            ms = 0
            for rep in range(cfg["passes"]):
                group = select(arm, rep=rep)
                check(len(group)*batch_size == cfg["queries_per_pass"], "incomplete pass")
                check([int(r["batch"]) for r in group] ==
                      list(range(rep*len(group), (rep+1)*len(group))), "unexpected batch IDs")
                check(min(int(r["admit_tick"]) for r in group) == 0, "pass origin")
                ms += max(int(r["end_tick"]) for r in group) / TICKS_MS
            lat = [(int(r["end_tick"])-int(r["admit_tick"]))/TICKS_MS for r in arm]
            # All 64 queries in a batch finish together. Use nearest rank.
            p99 = sorted(lat)[math.ceil(.99*len(lat))-1]
            pages = sum(int(r["pages"]) for r in arm)
            stats = dict(ms=ms, qps=batch_size*len(arm)/ms*1000,
                         mean_ms=mean(lat), p99_ms=p99,
                         bank_wait_pct=100*sum(int(r["bank_wait_pages"]) for r in arm)/pages,
                         mean_bank_wait_us=sum(int(r["bank_wait_ticks"]) for r in arm)*1000/TICKS_MS/pages)
            for key, val in stats.items():
                check(math.isclose(val, float(saved[key]), rel_tol=1e-9, abs_tol=1e-9), (mode, grain, key))
            check(p99 == max(lat) and pages == int(saved["pages"]), "tail or page accounting")
            result[f"{mode}_{grain}"] = stats
    return result


def trace(cfg):
    path = E32 / "results/scores-bounded-001/raw/commands.bin"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    check(digest == read_json(CONF / "manifest.json")["input_sha256"][str(path.relative_to(ROOT))], "SQ hash")
    gpu = read_json(E32 / "results/verify-gpu-scores-001/raw/run.log")
    host = read_json(E32 / "results/verify-host-scores-001/raw/run.log")
    check(gpu["commands_sha256"] == host["commands_sha256"] == digest, "GPU/CPU commands")
    scores = rows(E32 / "results/scores-bounded-001/raw/scores.csv")
    seg = select(scores, grain=262144)
    check(len(seg) == cfg["passes"]*cfg["queries_per_pass"]//cfg["batch"], "batch count")
    check(sum(int(r["records"]) for r in seg) == gpu["candidate_distances_per_arm"], "candidate count")
    gates = rows(CONF / "gates.csv")
    first = one(gates, bank_mode="fifo", grain=262144, rep=0, batch=0, ordinal=0)
    check(int(first["start_page"]) == 0 and int(first["end_page"]) >= cfg["qd"]
          and first["first_issue_tick"] == first["ready_tick"], "first prefix or initial admission")
    commands = np.memmap(path, "<u4", mode="r").reshape(-1, 2)
    width_hist = np.zeros(5, dtype=np.int64)
    banks = cfg["channels"]*cfg["dies_per_channel"]*cfg["banks_per_die"]
    counts = np.zeros((cfg["passes"], banks), dtype=np.int64)
    offset = 0
    for i, r in enumerate(seg):
        other = one(scores, grain=0, batch=i)
        check(int(r["batch"]) == i and all(other[k] == r[k] for k in
              ("pages", "records", "distance_sha256", "top_sha256")), "paired scores")
        end = offset + int(r["pages"])
        x, z = commands[offset:end].T  # 64 B local address, packed range and channel
        width, ch = z >> 4, z & 15
        check(np.all((x % 16 == 0) & (width >= 1) & (width <= 4-(x % 64)//16)), "invalid range")
        page = (x // 64)*16 + ch
        check(np.all(page[1:] > page[:-1]), "batch order or duplicate page")
        counts[i*cfg["batch"]//cfg["queries_per_pass"]] += np.bincount(page % banks, minlength=banks)
        width_hist += np.bincount(width, minlength=5)
        offset = end
    check(offset == len(commands) == gpu["pages_per_arm"], "trace size")
    wire = int(width_hist @ np.arange(5))*1024
    check(wire == gpu["transmitted_bytes_per_arm"], "range bytes")
    z = commands[:cfg["qd"], 1]
    # Counterfactual immediate, non-burst expansion. No arrival timing inferred.
    parts = np.bincount(z & 15, weights=(z >> 4)*16, minlength=16).astype(int)
    q = cfg["queries_per_pass"]*cfg["passes"]
    per_query = len(commands)/q
    rate = per_query*TARGET_QPS
    sense_s = cfg["sense_us"]*1e-6
    t_hot = int(counts.max(axis=1).sum())*sense_s
    return dict(sha256=digest, queries=q, pages=len(commands), pages_per_query=per_query,
                candidate_distances=gpu["candidate_distances_per_arm"], hits_by_pass=gpu["hits_by_pass"],
                widths_1_to_4_KiB=width_hist[1:].tolist(), wire_bytes=wire,
                beats_64B=wire//64, beats_per_range=wire/64/len(commands),
                first_qd_beats_by_channel=parts.tolist(), first_qd_beats=int(parts.sum()),
                single_sense_per_bank_ideal_qps=banks/sense_s/per_query,
                hottest_bank_pages_by_pass=counts.max(axis=1).tolist(),
                hottest_bank_id_by_pass=counts.argmax(axis=1).tolist(),
                single_sense_per_bank_trace_ceiling_qps=q/t_hot,
                target_qps=TARGET_QPS, target_senses_per_s=rate,
                target_min_parallel_senses=math.ceil(rate*sense_s),
                target_max_interval_us_if_balanced=banks*1e6/rate,
                target_max_interval_us_with_skew=q*1e6/TARGET_QPS/int(counts.max(axis=1).sum()),
                target_full_page_core_GBps=rate*cfg["page_bytes"]/1e9,
                target_range_GBps=TARGET_QPS*wire/q/1e9)


def comparisons():
    burst = read_json(CAL / "hbf-open-arrival-contention/result.json")["traces"]
    slug = read_json(CAL / "slug-hbf-anns/summary.json")
    out = {}
    for name in ("ivf", "graph-exact"):
        with gzip.open(CAL / "laion-hbf-page-cross-model" / name / "page-pairs.csv.gz", "rt") as stream:
            pairs = list(csv.DictReader(stream))
        local = [(int(r["local_done_ps"])-int(r["local_issue_ps"]))/1000 for r in pairs]
        ref = [float(r["flash_done_ns"])-int(r["local_issue_ps"])/1000 for r in pairs]
        (point,) = [p for p in burst[name]["points"] if p["interval_ns"] == 0]
        p99 = [point[k]["page_response_ns"]["p99"] for k in ("eventlab", "flashlab")]
        sift = slug[name.split("-")[0]]["totals"]["2720"]
        out[name] = dict(laion_pages=len(pairs),
                         paired_abs_relative_pct=100*mean(abs(a/b-1) for a,b in zip(local,ref,strict=True)),
                         mean_ratio_delta_pct=100*(mean(local)/mean(ref)-1),
                         first_frontier_pages=burst[name]["requests"],
                         simultaneous_p99_us=[t/1000 for t in p99],
                         simultaneous_p99_delta_pct=100*(p99[0]/p99[1]-1),
                         sift_total_delta_pct_by_width={w:100*(r["hbf_ps"]/1000/r["native_ns"]-1)
                                                        for w,r in sift.items()})
    return out


def main():
    cfg = read_json(E32 / "configs/paired.json")
    check((cfg["channels"],cfg["dies_per_channel"],cfg["banks_per_die"],cfg["page_bytes"],
           cfg["qd"],cfg["sense_us"]) == (16,4,16,4096,20000,20), "unexpected E032 profile")
    data = trace(cfg)
    times = clocks(cfg)
    check(times["fifo_262144"]["qps"] <= data["single_sense_per_bank_trace_ceiling_qps"], "bank bound")
    prior = rows(EXP / "E031_spann-segment-submit/results/replay-confirm-001/raw/passes.csv")
    base = one(prior, scenario="early", grain=262144, rep="both")
    elapsed = float(base["ms"])
    check((int(base["pages"]), int(base["wire_bytes"])) == (data["pages"], data["wire_bytes"]), "E031 totals")
    layers = {k:v/elapsed/1e6 for k,v in dict(full_page_core=data["pages"]*cfg["page_bytes"],
              returned=data["wire_bytes"], useful=int(base["useful_bytes"])).items()}
    paper = rows(CAL / "paper-curves/v2-20261124/curves.csv")
    haven = read_json(CAL / "normal-read-v1/external-curve-status.json")["rows"]
    output = dict(E032=data, clocks=times,
                  parallel_over_fifo=times["parallel_262144"]["qps"]/times["fifo_262144"]["qps"],
                  E031_GBps=layers, cross_model=comparisons(),
                  paper_rows=len(paper), missing_paper_refs=sum(not r["paper_GBps"] for r in paper),
                  haven_rows=len(haven), missing_haven_predictions=sum(r["prediction"] is None for r in haven))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
