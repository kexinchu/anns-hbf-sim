"""T091. Reconcile archived requests, bills, timings and summaries, no simulation."""
import csv
import math
import sys
from collections import defaultdict
from statistics import median

from audit import E, P, check_raw, exp, np, reference


def table(run, filename):
    with check_raw(E / "results" / run / "raw" / filename).open() as f:
        return [{k: v if k == "case" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def check(row, **fields):
    for key, value in fields.items():
        assert math.isclose(row[key], value, rel_tol=5e-12, abs_tol=1e-8), (row, key, value)


def group(run, filename):
    bins = defaultdict(list)
    for row in table(run, filename):
        bins[row["case"], int(row["P"]), int(row["grain"]), int(row["slots"])].append(row)
    return bins


def segment_times(run, name):
    sets = defaultdict(list)
    for x in table(run, name):
        if x["trial"] >= 0:
            sets[int(x["P"]), int(x["batch"]), int(x["seg"])].append(x)
    assert len(sets) == 8 * 64
    return {k: {field: median(t[field] for t in values) for field in values[0]} for k, values in sets.items()}


def bills(run, base, parts, refs, gpu, hot, disp):
    cold = segment_times(gpu, "timing.csv")
    warm = segment_times(hot, "hot.csv") if hot else None
    archived = {(x["P"], x["batch"], x["seg"]): x for x in table(run, "bills.csv")}
    assert len(archived) == 7 * 64
    for i, (a, z) in enumerate(parts):
        b, j = divmod(i, 2)
        original = int(refs[a:z].sum())
        for p in P:
            r = archived[p, b, j]
            warmcost = warm if warm else cold
            def cost(table, field, prefix=p):
                return table[prefix, b, j][field]
            cold_ratio = cost(cold, "distance_us") / cost(cold, "distance_us", 0)
            hot_ratio = cost(warmcost, "distance_us") / cost(warmcost, "distance_us", 0)
            survivors = cost(cold, "refs")
            assert cost(cold, "refs", 0) == original
            for f in ("tiles", "refs"):
                assert cost(cold, f) == cost(warmcost, f)
            scale = 14.56128 / 67 / 1000
            score = max(base[i, 1] * max(cold_ratio, hot_ratio), survivors * 1040 / 4.8e9)
            def projected(prefix):
                value = cost(cold, "release_us", prefix)
                for k, coefficient in (("list_us", 1), ("merge_us", 132 / 64)):
                    local = cost(cold, k, prefix)
                    value += min(local, max(1, local * scale * 1000 * coefficient))
                return value
            tail = base[i, 2] + (projected(p) - projected(0)) / 1000
            bound = max(cost(warmcost, "bound_us") * scale, cost(cold, "bound_us") * 256.032 / 4.8e6)
            issue = scale * (cost(cold, "compact_us") + cost(cold, "publish_us"))
            traffic = original * (p + 16)
            check(r, lo=a, hi=z, original_refs=original, surviving_refs=survivors,
                  followups=cost(cold, "pages"), cold_ratio=cold_ratio, hot_ratio=hot_ratio,
                  score_ms=score, busy_score_ms=max(score, survivors * 1040 / 1.8e9),
                  tail_ms=tail, predicate_ms=bound, pack_publish_ms=issue,
                  feedback_ms=max(bound, traffic / 4.8e9) + issue,
                  busy_feedback_ms=max(bound, traffic / 1.8e9) + issue)
    costs = defaultdict(list)
    for row in table(disp, "dispatch.csv"):
        if row["trial"] >= 0:
            check(row, charge_us=max(row["device_us"], row["wall_us"]))
            costs[row["grain"]].append(row["charge_us"])
    charge = {g: median(times) for g, times in costs.items()}
    assert len(charge) == 5 and all(len(t) == 15 for t in costs.values())
    for row in table(run, "dispatch_cost.csv"):
        check(row, us=charge[row["grain"]])
    print("PASS costs for 448 segments, 5 dispatch medians, hot", hot)
    return archived, charge


def audit(run, gpu="gpu-001", hot="gpu-hot-001", disp="dispatch-001"):
    cuts, _, masks, refs, _ = reference()
    prior = np.load(check_raw(exp(27) / "results/replay-001/raw/timeline.npz"))
    meta, work = prior["parallel_span_meta"], prior["parallel_span_work"]
    parts = [(a, min(a + 524288, end)) for start, end in zip(cuts[:-1], cuts[1:])
             for a in range(start, end, 524288)]
    jobs, passes, batches = [group(run, file) for file in ("grid.csv", "passes.csv", "batches.csv")]
    assert jobs.keys() == passes.keys() == batches.keys()
    if run.startswith("grid"):
        assert set(jobs) == {("feedback", p, g, 2) for p in P for g in (1024, 4096, 16384, 65536, 524288)} | {
            ("span", 1024, 0, 0), ("span", 1024, 0, 2)}
    if run.startswith("base"):
        assert set(jobs) == {("span", 1024, 0, i) for i in (0, 1, 2)}
    phased = any(g > 0 for _, p, g, slots in jobs)
    if phased:
        invoice, rates = bills(run, work, parts, refs, gpu, None if hot == "-" else hot, disp)
    width = np.array([max([i for i in range(4) if m & (1 << i)], default=-1) -
                      min([i for i in range(4) if m & (1 << i)], default=0) + 1 for m in range(16)])
    count = np.array([i.bit_count() for i in range(16)])
    orig = np.stack([np.bincount(masks[a:z], minlength=16) for a, z in parts])
    expected = {}
    for p in {k[1] for k in jobs}:
        nr = np.array([refs[a:z].sum() for a, z in parts], "i8")
        suffix = np.zeros_like(orig)
        if p < 1024:
            raw = E / "results" / gpu / "raw"
            m = np.memmap(check_raw(raw / f"p{p}.u8"), "u1", "r")
            v = np.memmap(check_raw(raw / f"r{p}.u16"), "<u2", "r")
            for i, (a, z) in enumerate(parts):
                suffix[i] = np.bincount(m[a:z], minlength=16)
                nr[i] = v[a:z].sum()
                check(invoice[p, *divmod(i, 2)], surviving_refs=nr[i], followups=suffix[i, 1:].sum())
        combined = orig * p + suffix * (1024 - p)
        expected[p] = np.column_stack((orig.sum(1), suffix[:, 1:].sum(1), nr,
                                       combined @ width, combined @ count, (orig @ count) * 1024))
    for key, totals in jobs.items():
        name, p, g, slots = key
        assert len(totals) == 1 and len(passes[key]) == 2 and len(batches[key]) == 32
        rows = sorted(batches[key], key=lambda r: r["batch"])
        two = sorted(passes[key], key=lambda x: x["rep"])
        cost = rates[g] if g and name != "free" else 0
        for b, r in enumerate(rows):
            assert r["batch"] == b and r["admit"] <= r["front"] <= r["publish"] <= r["first"]
            assert r["first"] < min(r["ready0"], r["ready1"]) and max(r["ready0"], r["ready1"]) < r["finish"]
            assert 0 <= r["hits"] <= r["supplements"] and 0 <= r["first_hits"] <= r["pages"]
            if slots == 0:
                assert r["first_hits"] == r["hits"] == 0
            if slots == 3:
                assert r["hits"] == r["supplements"]
            count0, need, live, wire, useful, initial = expected[p][2*b:2*b+2].sum(0)
            first = r["publish"] - r["front"]
            check(r, admit=0 if b % 16 < 2 else rows[b-2]["finish"], pages=count0,
                  refs=live if g or "ack_to_issue" in r else 0, supplements=need, wire=wire, useful=useful, equivalent=initial)
            if "ack_to_issue" in r:
                assert r["ack_to_issue"] >= r["qd_wait"] >= 0
            assert abs(first - meta[b, 4]) < 2e-10
            assert 0 <= useful <= wire <= count0 * 4096 and useful <= initial
            if not g:
                old = prior["parallel_span"]
                same = old[old[:, 0] == meta[b, 0]]
                assert len(same) == 2 and r["first_hits"] == 0
                times = [r[f] for f in "admit front publish first ready0 ready1 finish".split()]
                np.testing.assert_allclose(times, [*same[0, 2:6], *same[:, 6], same[1, 10]], rtol=0, atol=1e-10)
            groups = 0
            score = decision = other = upper = 0.
            for j in (0, 1):
                i = b * 2 + j
                a, z = parts[i]
                other += work[i, 0] + work[i, 3]
                if not g:
                    score += work[i, 1]
                    other += work[i, 2]
                    upper += work[i, 4] - work[i, 1]
                    continue
                assert 524288 % g == 0
                groups += math.ceil((z - a) / g)
                bill = invoice[p, b, j]
                score += bill["score_ms"]
                other += bill["tail_ms"]
                upper += bill["busy_score_ms"] - bill["score_ms"]
                if name != "free":
                    decision += bill["feedback_ms"]
                    upper += bill["busy_feedback_ms"] - bill["feedback_ms"]
            check(r, groups=groups, score=score, other=other)
            tolerance = (groups + 3) / 6e9
            assert abs(r["decision"] - decision) <= tolerance and abs(r["scheduling"] - groups * cost / 1000) <= tolerance
            assert 0 <= r["stall"] <= upper + 4 * tolerance
            assert r["lag"] >= r["scheduling"] + r["decision"] - 1.e-8
        for repeat, s in enumerate(two + totals):
            pair = repeat == 2
            lines = rows if pair else rows[16*repeat:16*repeat+16]
            n = len(lines)
            elapsed = rows[15]["finish"] + rows[31]["finish"] if pair else lines[-1]["finish"]
            def acc(field):
                return sum(r[field] for r in lines)
            latency = [r["finish"] - r["admit"] for r in lines]
            ms = sum(latency) / n
            assert s["rep"] == (-1 if pair else repeat) and 0 < s["avg_qd"] <= 20000
            cost_keys = "decision scheduling score other stall".split()
            front = acc("publish") - acc("front")
            residual = elapsed - front - sum(acc(f) for f in cost_keys)
            assert residual >= -1e-8
            check(s, ms=elapsed, mean_ms=ms, p99_ms=max(latency), qps=n * 64000 / elapsed,
                  recall=9735 / 10240, pages=acc("pages"), first_hits=acc("first_hits"),
                  supplements=acc("supplements"), hits=acc("hits"),
                  hit_pct=100 * acc("hits") / max(1, acc("supplements")),
                  sense=acc("pages") + acc("supplements") - acc("first_hits") - acc("hits"),
                  re_sense=acc("supplements") - acc("hits"),
                  surviving_refs=sum(expected[p][2*int(r["batch"]):2*int(r["batch"])+2, 2].sum() for r in lines),
                  useful_bytes=acc("useful"), initial_bytes=acc("equivalent"), wire_bytes=acc("wire"),
                  groups=acc("groups"),
                  dispatch_per_group_us=cost, front_us=front * 1000 / n, wait_us=residual * 1000 / n,
                  wall_us=elapsed * 1000 / n, useful_gbs=acc("useful") / 1e6 / elapsed,
                  equiv_gbs=acc("equivalent") / 1e6 / elapsed, wire_gbs=acc("wire") / 1e6 / elapsed,
                  vram_gib=5.19135599956 + ((2*(1048576*24 + 2240*4096*5) + 2**26) / 2**30 if g else 0),
                  **{k+"_us": acc(k) * 1000 / n for k in cost_keys})
            average_lag = acc("lag") * 1000 / max(1, acc("groups"))
            if "ack_to_issue_us" in s:
                check(s, ready_to_feedback_us=average_lag,
                      ack_to_issue_us=acc("ack_to_issue") * 1000 / max(1, acc("supplements")),
                      qd_wait_us=acc("qd_wait") * 1000 / max(1, acc("supplements")))
            else:
                check(s, ready_to_submit_us=average_lag)
            if pair:
                check(s, passed=int(s["vram_gib"] <= 7 and all(r["mean_ms"] <= 10 for r in two)),
                      qps0=two[0]["qps"], qps1=two[1]["qps"], mean0=two[0]["mean_ms"], mean1=two[1]["mean_ms"],
                      avg_qd=sum(r["avg_qd"] * r["ms"] for r in two) / elapsed)
    print("PASS", run, len(jobs), "cases,", 32 * len(jobs), "batches, matching clocks, traffic, SLO and costs")
    for case in sorted(set(key[0] for key in jobs)):
        eligible = [v[0] for k, v in jobs.items() if k[0] == case and v[0]["passed"]]
        for field in ("qps", "useful_gbs", "hit_pct") if eligible else ():
            top = max(eligible, key=lambda s: s[field])
            print(case, len(eligible), "eligible, best", field, "P/G/slots", top["P"], top["grain"], top["slots"], top[field])


if __name__ == "__main__":
    audit(*sys.argv[1:])
