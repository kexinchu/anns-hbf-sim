"""Paired batch costs and a cold-code wait ceiling on the common 30M workload."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream30"))
import media

OUTPUT = Path("build/delta30")
STRICT = Path("build/laion-ivf/strict256")
SEEDS = (12933, 84519)


def gate_ceiling():
    """W=1 native demand-only gates, in ms, for each group of four actual queries."""
    short = np.load(STRICT / "30m.p480.k512.short.npy")[256:].reshape(-1, 4, 512)
    with np.load(STRICT / "30m.p480.k512.final.npz") as final:
        ids = final["ids"][256:].reshape(-1, 4, 256)
    times = {}
    for kind in ("cold", "raw"):
        traces = []
        for s, v in zip(short, ids, strict=True):
            if kind == "cold":
                pages = np.unique(s[s >= 6_500_000] // 8) + media.COLD
            else:
                pages = np.unique(v // 4)
            traces.append([pages.astype("i4")])
        empty = [[None] for _ in traces]
        d = media.prepare(np.zeros((len(traces), 1)), empty, traces)
        times[kind] = media.isolate(d, prefetch=False)["service_ms"]
    return times


def summarize(x):
    x = np.asarray(x)
    return dict(mean=float(np.mean(x)), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), n=int(x.size))


def bootstrap(sequences):
    """Resample consecutive 32-microbatch blocks within each observed seed."""
    rng = np.random.default_rng(12012)
    seed_replicates = []
    for x in sequences:
        n = len(x)
        blocks = (n + 31) // 32
        sums = np.convolve(np.r_[x, x[:31]], np.ones(32), mode="valid")[:n]
        idx = rng.integers(n, size=(4000, blocks))
        seed_replicates.append(sums[idx].mean(axis=1) / 32.)
    combined = np.mean(seed_replicates, axis=0)
    return np.percentile(combined, [2.5, 97.5]).tolist()


def read_pair(path, gates):
    with np.load(path) as d:
        rows = d["rows"]
        _, _, r, s, *_ = path.name.split(".")
        rate, seed = int(r[1:]), int(s[1:])
        arrival = d["arrival_ms"]
        ref = np.random.default_rng(seed).exponential(1000 / rate, size=arrival.size).cumsum().reshape(arrival.shape)
        np.testing.assert_equal(arrival, ref)
        expected = np.random.default_rng(np.random.SeedSequence([seed, 4096])).integers(
            0, 256, len(rows), dtype="i4")
        np.testing.assert_equal(rows, expected)
        for arm in ("native", "delta"):
            start = np.maximum(arrival[:, -1], np.r_[0., d[f"{arm}_done_ms"][:-1]])
            np.testing.assert_allclose(start + d[f"{arm}_service_ms"], d[f"{arm}_done_ms"], atol=1e-8, rtol=0)
        cut = int(len(rows) * .2)
        native_wait = d["native_exposed_hbf_ms"]
        delta_wait = d["delta_exposed_hbf_ms"]
        np.testing.assert_allclose(d["native_raw_stall_ms"], d["delta_raw_stall_ms"], rtol=0, atol=.00002)
        np.testing.assert_equal(d["delta_raw_spec_issued"], np.zeros(len(rows)))
        np.testing.assert_allclose(native_wait, (gates["cold"] + gates["raw"])[rows], atol=.00002, rtol=0)
        inc_scan = d["delta_scan_and_plan_ms"] - d["native_scan_and_plan_ms"]
        saved = native_wait - delta_wait
        net = d["delta_service_ms"] - d["native_service_ms"]
        inc_gpu = ((d["delta_service_ms"] - delta_wait) -
                   (d["native_service_ms"] - native_wait))
        np.testing.assert_allclose(net, inc_gpu - saved, atol=.00001, rtol=0)
        metrics = dict(publish_path_us=inc_scan, hbf_saved_us=saved,
                       scan_minus_saved_us=inc_scan-saved, service_change_us=net,
                       gpu_sw_change_us=inc_gpu, native_cold_ceiling_us=gates["cold"][rows],
                       native_raw_wait_us=gates["raw"][rows])
        return {k: v[cut:]*1000 for k,v in metrics.items()}


def trial_reports(gates, folder):
    pairs = {}
    for path in sorted(folder.glob("pair.b4.r*.s*.8s.npz")):
        _,_,r,s,*_ = path.name.split(".")
        pairs.setdefault(int(r[1:]), {})[int(s[1:])] = read_pair(path,gates)
    rows = []
    for rate, seeds in sorted(pairs.items()):
        if set(seeds) != set(SEEDS):
            continue
        for metric in seeds[SEEDS[0]]:
            sequences = [seeds[seed][metric] for seed in SEEDS]
            lo, hi = bootstrap(sequences)
            item = dict(offered_qps=rate, metric=metric, **summarize(np.concatenate(sequences)),
                        bootstrap_low=lo, bootstrap_high=hi)
            for seed, seq in zip(SEEDS,sequences,strict=True):
                item[f"mean_s{seed}"] = seq.mean()
            n = round(rate * 8 / 4)
            cut = int(n * .2)
            first = [(np.arange(cut, n) + int(seed == 84519)) % 2 == 0 for seed in SEEDS]
            item["mean_native_first"] = np.mean([x[mask].mean() for x, mask in zip(sequences, first, strict=True)])
            item["mean_delta_first"] = np.mean([x[~mask].mean() for x, mask in zip(sequences, first, strict=True)])
            rows.append(item)
    return rows


def throughput_results(folder):
    grouped = {}
    for path in sorted(folder.glob("pair.b4.r*.s*.8s.*.json")):
        value = json.loads(path.read_text())
        grouped.setdefault((value["arm"], value["offered_qps"]), {})[value["seed"]] = value
    trials = []
    results = []
    def seed_trial(r, run):
        return dict(run=run, arm=r["arm"], offered_qps=r["offered_qps"], seed=r["seed"],
                    mean_target=r["mean_ms"]<=10, legacy_stability=r["passed"], **{k:r[k] for k in (
                        "completed_qps", "mean_ms", "p99_ms", "late_mean_ms", "tier_GBps",
                        "cold_spec_issued_per_q", "cold_spec_waste_per_q", "peak_gib", "gpu_checks")})
    for (arm, rate), seeds in sorted(grouped.items()):
        trials.extend(seed_trial(r, "primary") for _, r in sorted(seeds.items()))
        if set(seeds) != set(SEEDS):
            continue
        records = list(seeds.values())
        assert all(r["peak_gib"] <= 7 and abs(r["recall"] - .965625) < 1e-7 for r in records)
        for r in records:
            assert r["raw_spec_issued"] == 0
            total = r["physical_return_pages"]
            np.testing.assert_allclose(total * 4096 / r["elapsed_ms"] / 1e6, r["tier_GBps"])
            assert (r["cold_spec_issued"] == r["cold_spec_waste"] +
                    r["cold_need_inflight"] + r["cold_need_cached"])
        keys = ("completed_qps", "mean_ms", "late_mean_ms", "p99_ms", "tier_GBps",
                "cold_spec_issued_per_q", "cold_spec_waste_per_q", "cold_need_cached_per_q",
                "cold_need_inflight_per_q", "cold_need_miss_per_q")
        result = {k:float(np.mean([r[k] for r in records])) for k in keys}
        mean_target = [r["mean_ms"] <= 10 for r in records]
        result.update(arm=arm, offered_qps=rate, passed_both=all(mean_target),
                      seeds_passing=sum(mean_target), legacy_stability_both=all(r["passed"] for r in records),
                      completed_arrival_ratio_min=min(r["completed_qps"]/r["realized_offered_qps"] for r in records),
                      worst_seed_mean_ms=max(r["mean_ms"] for r in records),
                      worst_mean_window_ms=max(max(r["mean_ms"], r["late_mean_ms"]) for r in records))
        results.append(result)
    for path in sorted((folder/"repeat").glob("pair.b4.r*.s*.8s.*.json")):
        trials.append(seed_trial(json.loads(path.read_text()), "repeat"))
    write_csv(trials, folder/"trials.csv")
    return results


def write_csv(rows, path):
    if rows:
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def matched_break_even(folder):
    control = OUTPUT/"kernel"/"gate_control.npz"
    traces = [folder/f"pair.b4.r750.s{seed}.8s.npz" for seed in SEEDS]
    if folder.resolve() != (OUTPUT/"epilogue").resolve() or not all(p.exists() for p in [control, *traces]):
        return
    with np.load(control) as d:
        assert d["arms"].tolist() == ["native", "empty", "enabled"]
        gpu_us = d["latency_us"][:, :, :, 0]
        cost = (gpu_us[:, :, 2]-gpu_us[:, :, 1]).mean(axis=0)
    count = np.zeros(len(cost), dtype=int)
    saved = np.zeros_like(cost)
    for path in traces:
        with np.load(path) as d:
            cut = int(.2*len(d["rows"]))
            groups = d["rows"][cut:]
            np.add.at(count, groups, 1)
            np.add.at(saved, groups, 1000*(d["native_cold_stall_ms"]-d["delta_cold_stall_ms"])[cut:])
    covered = count > 0
    net = saved[covered]/count[covered] - cost[covered]
    rng = np.random.default_rng(675148)
    samples = net[rng.integers(len(net), size=(4000, len(net)))].mean(axis=1)
    result = dict(offered_qps=750, different_gpu_runs=True, distinct_query_batches=int(covered.sum()),
                  measured_microbatches=int(count.sum()), equal_weight_per_distinct_query_batch=True,
                  marginal_publication_us=cost[covered].mean(), cold_wait_saved_us=np.mean(saved[covered]/count[covered]),
                  saved_minus_marginal_cost_us=net.mean(), query_group_bootstrap_95_us=np.percentile(samples, [2.5,97.5]).tolist())
    (folder/"break_even.json").write_text(json.dumps(result, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=OUTPUT/"online")
    opt = p.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    gates = gate_ceiling()
    ceiling = {k+"_us":summarize(v*1000) for k,v in gates.items()}
    print(json.dumps(ceiling, indent=2))
    (OUTPUT/"native_gate_ceiling.json").write_text(json.dumps(ceiling, indent=2)+"\n")
    write_csv(trial_reports(gates, opt.folder), opt.folder/"paired_costs.csv")
    write_csv(throughput_results(opt.folder), opt.folder/"throughput.csv")
    matched_break_even(opt.folder)


if __name__ == "__main__":
    main()
