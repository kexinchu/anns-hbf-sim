"""Replay the archived ogbn-arxiv matching IVF search with different LP refresh rules.

From the repo root (requires the same dependencies and downloaded corpus as index_pricing.py):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python calibration/anns-constrained-matching/lazy_pricing.py
"""
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import faiss
import numpy as np
import scipy

from index_pricing import BATCH, BUDGETS, Directory, K, Matcher, PILOT, load, run

HERE = Path(__file__).resolve().parent
# Float64 scores at unit scale. A slack of eps can change the total by at most K * eps
# if the previous optimum is attained. This is a numerical tolerance, not a routing knob.
EPS = 1e-12
PERIODS = {"always": 1, "every2": 2, "every4": 4, "every8": 8}
POLICIES = (*PERIODS, "certified", "frozen", "static_matchings")


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


class Tracer:
    """Only intercept the matching solver. All row routing and scoring stay in the original run()."""
    def __init__(self, base, policy):
        self.base = base
        self.policy = policy
        self.prices = None
        self.bound = None
        self.history = []
        self.cutoffs = {}
        self.checked = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def dual(self, values, ids):
        new = ids[self.checked:]
        prior = self.bound
        check_us = None
        excess = None
        if self.prices is None:
            solve = True
        elif self.policy == "certified":
            start = perf_counter_ns()
            excess = float(np.max(values[new] - self.prices[self.pairs[new]]))
            solve = excess > EPS
            check_us = (perf_counter_ns() - start) / 1000
        else:
            solve = len(self.history) % PERIODS[self.policy] == 0

        lp_us = None
        audit_gap = None
        audit_violation = None
        if solve:
            start = perf_counter_ns()
            self.prices, self.bound = self.base.dual(values, ids)
            lp_us = (perf_counter_ns() - start) / 1000
        if self.policy == "certified":
            # Independent, offline audit: the reference uses a Hungarian matching and
            # tests every row against the retained/generated dual, including old rows.
            objective = self.base.primal(values, ids)[1]
            audit_gap = abs(objective - self.bound)
            audit_violation = max(0.0, float(np.max(values[ids] - self.prices[self.pairs[ids]])))
            assert audit_gap <= K * EPS and audit_violation <= EPS

        self.history.append(dict(n=len(ids), solved=bool(solve), lp_us=lp_us, check_us=check_us,
                                 bound=float(self.bound), excess=excess,
                                 price_hash=hashlib.sha256(np.round(self.prices, 12).astype("<f8").tobytes()).hexdigest(),
                                 audit_gap=audit_gap, audit_violation=audit_violation,
                                 unchanged_after_violation=bool(excess is not None and solve and abs(self.bound-prior) <= K*EPS)))
        self.checked = len(ids)
        return self.prices, self.bound

    def primal(self, values, ids):
        self.cutoffs[len(ids)] = ids.copy()
        return self.base.primal(values, ids)


def metrics(output, tracer):
    result = {}
    for budget in BUDGETS:
        stats = output[str(budget)]
        history = [d for d in tracer.history if d["n"] < budget]
        lps = [d["lp_us"] for d in history if d["solved"]]
        checks = [d["check_us"] for d in history if d["check_us"] is not None]
        result[str(budget)] = dict(regret=stats["regret"], id_hits=stats["hits"],
                                    final_matching_optimal=int(stats["exact"]), scored_rows=stats["score_rows"],
                                    ordered_rows_sha256=digest(tracer.cutoffs[budget]),
                                    lp_calls=len(lps), lp_us=sum(lps), checks=len(checks), checks_us=sum(checks),
                                    routing_match_calls=stats["routing_match_calls"],
                                    skipped=len(history)-len(lps),
                                    unchanged_after_violation=sum(d["unchanged_after_violation"] for d in history))
    return result


def compare_routes(always, certified):
    rows_a = always.cutoffs[BUDGETS[-1]]
    rows_c = certified.cutoffs[BUDGETS[-1]]
    out = {}
    for budget in BUDGETS:
        diffs = np.flatnonzero(rows_a[:budget] != rows_c[:budget])
        measure = dict(same_order=not bool(len(diffs)), same_set=set(rows_a[:budget]) == set(rows_c[:budget]),
                       common_rows=len(set(rows_a[:budget]) & set(rows_c[:budget])))
        if len(diffs):
            start = int(diffs[0]) // BATCH * BATCH
            a = next(h for h in always.history if h["n"] == start)
            c = next(h for h in certified.history if h["n"] == start)
            assert start >= PILOT and not c["solved"] and abs(a["bound"]-c["bound"]) <= K*EPS
            measure.update(first_distinct_batch_after=start,
                           price_vectors_differ=a["price_hash"]!=c["price_hash"])
        out[str(budget)] = measure
    return out


def main():
    faiss.omp_set_num_threads(1)
    reference_file = HERE / "index-pricing.json"
    ref = json.loads(reference_file.read_text())
    allx, subjects, years, train, _ = load()
    allx /= np.linalg.norm(allx, axis=1)[:, None]
    x = np.ascontiguousarray(allx[train])
    m = Matcher(np.unique(subjects[train], return_inverse=True)[1],
                np.unique(years[train], return_inverse=True)[1], train)
    directory = Directory(x, m)
    assert directory.fit_assignment_hash == ref["index"]["assignment_sha256_i32le"]
    data = []
    durations = {p: {str(b): [] for b in BUDGETS} for p in POLICIES}
    audit = {"max_primal_dual_gap": 0., "max_row_violation": 0., "skip_audits": 0, "full_audits": 0}
    for i, ref_row in enumerate(ref["details"]):
        qid = ref_row["qid"]
        q = allx[qid]
        gold = np.einsum("ij,j->i", x, q, optimize=False)
        truth, best = m.primal(gold)
        assert train[truth].tolist() == ref_row["truth_ids"] and abs(best-ref_row["optimum"]) < 1e-12
        space = directory.open(q)
        pilot, _ = space.pilot()
        if i == 0:
            m.dual(gold, pilot)   # initialize HiGHS outside timing for every arm
        protocols = POLICIES[i % len(POLICIES):] + POLICIES[:i % len(POLICIES)]
        traces = {}
        runs = {}
        for p in protocols:
            route = {"static_matchings": "static_matchings", "frozen": "frozen_prices"}.get(p, "updated_prices")
            tracer = Tracer(m, p)
            directory.matcher = tracer
            try:
                search = run(space, x, q, pilot, route, truth, best)
            finally:
                directory.matcher = m
            if p in ("always", "frozen", "static_matchings"):
                assert search == ref_row["runs"][route]
            runs[p] = metrics(search, tracer)
            for budget in BUDGETS:
                durations[p][str(budget)].extend(h["lp_us"] for h in tracer.history if h["solved"] and h["n"] < budget)
            if p in ("always", "certified"):
                traces[p] = tracer
        for h in traces["certified"].history:
            audit["max_primal_dual_gap"] = max(audit["max_primal_dual_gap"], h["audit_gap"])
            audit["max_row_violation"] = max(audit["max_row_violation"], h["audit_violation"])
            audit["full_audits"] += 1
            audit["skip_audits"] += int(not h["solved"])
        data.append(dict(qid=qid, runs=runs, certified_vs_always=compare_routes(traces["always"],traces["certified"]),
                         certified_lp_at_paid_rows=[h["n"] for h in traces["certified"].history if h["solved"]]))
    summary, routes = {}, {}
    for b in map(str, BUDGETS):
        summary[b] = {}
        for p in POLICIES:
            rows = [r["runs"][p][b] for r in data]
            summary[b][p] = {k: float(np.mean([v[k] for v in rows])) for k in ("regret","id_hits","lp_calls",
                              "lp_us","checks","checks_us","routing_match_calls","skipped","unchanged_after_violation")}
            summary[b][p]["median_us_per_actual_lp"] = float(np.median(durations[p][b])) if durations[p][b] else None
            summary[b][p]["total_actual_lps"] = len(durations[p][b])
        pairs = [r["certified_vs_always"][b] for r in data]
        diffs = np.array([r["runs"]["certified"][b]["regret"]-r["runs"]["always"][b]["regret"] for r in data])
        routes[b] = dict(identical_order=sum(v["same_order"] for v in pairs), identical_set=sum(v["same_set"] for v in pairs),
                         divergence_at_distinct_optimal_prices=sum(v.get("price_vectors_differ",False) for v in pairs),
                         mean_common_rows=float(np.mean([v["common_rows"] for v in pairs])),
                         better_regret=int(np.sum(diffs < -EPS)), equal_regret=int(np.sum(np.abs(diffs) <= EPS)),
                         worse_regret=int(np.sum(diffs > EPS)))
    out = dict(reference=reference_file.name, reference_sha256=hashlib.sha256(reference_file.read_bytes()).hexdigest(),
               task=ref["task"], dataset=ref["dataset"], dataset_sha256=ref["sha256"], sampling=ref["sampling"],
               index=ref["index"], budgets=BUDGETS, batch=BATCH, pilot=PILOT, nqueries=len(data), tol=EPS,
               implementations={"always":"Resolve each batch.", "every2/every4/every8":"Resolve on a fixed batch clock, counting pilot as batch zero.",
                                "certified":"After the pilot, compare only this newly scored batch with the previous per-pair u+v+lambda. Resolve on any positive violation above eps.",
                                "frozen":"Solve once on the pilot.", "static_matchings":"Rebuild highest-proxy matchings from the directory, entirely score-blind, without a dual LP."},
               scope="All charge the exact same row budget. Certificates concern only scored rows at a routing decision; the reporting cutoff itself requires no refresh. Every final answer uses the exact primal matching on that arm's own observed rows. Reported regret in mean cosine per item is against the all-corpus optimum.",
               audit_rule="At every certified routing decision, independently re-solve its primal on all paid rows, and check feasibility on every paid raw row. Verifications are outside the reported routing LP/check timers.",
               timing="Single process, Faiss and BLAS single-thread, one warm-up LP, policy order rotated over queries. lp_us and checks_us are cumulative means per query. Median per actual LP includes edge collapse and HiGHS. Timers exclude sorting, scoring, pilot, evaluation and audit. No serving-time inference.",
               environment=dict(faiss=faiss.__version__, numpy=np.__version__, scipy=scipy.__version__,python=platform.python_version()),
               audit=audit, summary=summary, certified_vs_always=routes, queries=data)
    (HERE / "lazy-pricing.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(dict(audit=audit, summary=summary, certified_vs_always=routes), indent=2))


if __name__ == "__main__":
    main()
