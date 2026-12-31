"""One checkpoint intervention on the constrained IVF search. Reuse index_pricing.py's environment."""
import hashlib
import json
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np
from scipy.optimize import linprog

import index_pricing as ivf
from lazy_pricing import Tracer, digest
from probe import K, match

HERE = Path(__file__).resolve().parent
START = 1024
EXTRA = (256, 512)
ARMS = ("min_geometry_price", "max_geometry_price", "default_price", "zero_price", "ordinary_ivf")
TOL = 1e-9


def checkpoint(space, m, x, q, pilot):
    tracer = Tracer(m, "always")
    # Reproduce precisely the 1024 charged row IDs; don't read beyond that checkpoint.
    with patch.object(ivf, "BUDGETS", (START,)), patch.object(space.directory, "matcher", tracer):
        ivf.run(space, x, q, pilot, "updated_prices", [], np.inf)
    return tracer.cutoffs[START]


def visible_profile(space, remaining, pair_count):
    """Difference in pair frequency in the geometric head and the whole remaining directory."""
    counts = np.array([len(rows) for rows in remaining])
    weights = np.bincount(space.pair, weights=counts, minlength=pair_count) / counts.sum()
    wanted = EXTRA[-1]
    best = np.zeros(pair_count)
    for score in np.unique(space.proxy)[::-1]:
        ix = np.flatnonzero(space.proxy == score)
        n = counts[ix].sum()
        if not n:
            continue
        n_kept = min(wanted, n)
        # All remaining rows in a cell have the same proxy. Split a partial cell's mass
        # uniformly. Counts follow from the static posting lengths minus paid row counts.
        best += np.bincount(space.pair[ix], weights=counts[ix], minlength=pair_count) * (n_kept/n)
        wanted -= n_kept
        if wanted == 0:
            break
    assert wanted == 0
    weights = best / EXTRA[-1] - weights
    assert abs(weights.sum()) < 1e-12
    return weights


def choose_prices(m, seen_scores, seen, weights, best):
    pair_scores = m.heads(seen_scores, seen)[0]
    valid = np.isfinite(pair_scores.ravel())
    # A feasible K+1-matching proves lambda >= optimum_(K+1) - optimum_K.
    # With sum(u+v) + K*lambda = optimum_K and u,v>=0, this makes the whole
    # optimal face bounded and avoids imposing arbitrary bounds on the prices.
    next_best = match(pair_scores, K+1)[1]
    lower_lambda = next_best - best
    w = weights.reshape(m.a, m.b)
    # For a zero-sum pair contrast, the common lambda term cancels exactly.
    linear = np.r_[w.sum(axis=1), w.sum(axis=0), 0.]
    default, dual_objective = m.dual(seen_scores, seen)
    assert abs(dual_objective-best) < TOL
    prices = {"default_price": default}
    audit = {"default_price": dict(pair_contrast=float(weights @ default), objective_error=abs(dual_objective-best),
                                   max_violation=max(0.,float(np.max(seen_scores[seen]-default[m.pairs[seen]]))))}
    for arm, sign in (("min_geometry_price", 1), ("max_geometry_price", -1)):
        solution = linprog(sign*linear, A_ub=m.lhs[valid], b_ub=-pair_scores.ravel()[valid],
                           A_eq=m.cost[None,:], b_eq=[best], bounds=[(0,None)]*(m.a+m.b)+[(None,None)],
                           method="highs", options=dict(primal_feasibility_tolerance=TOL,dual_feasibility_tolerance=TOL))
        assert solution.success, solution.message
        z = solution.x
        assert lower_lambda-TOL <= z[-1] <= best/K+TOL
        price = (z[:m.a,None]+z[None,m.a:-1]+z[-1]).ravel()
        prices[arm] = price
        audit[arm] = dict(pair_contrast=float(weights @ price), objective_error=abs(float(z @ m.cost) - best),
                          max_violation=max(0.,float(np.max(seen_scores[seen]-price[m.pairs[seen]]))))
    assert all(a["objective_error"] <= TOL and a["max_violation"] <= TOL for a in audit.values())
    lo, nominal, hi = (audit[a]["pair_contrast"] for a in ("min_geometry_price","default_price","max_geometry_price"))
    assert lo-TOL <= nominal <= hi+TOL
    return prices, audit


def propose(space, remaining, paid, prices):
    proposals = {}
    for arm in ARMS:
        if arm == "ordinary_ivf":
            order = [rows[~paid[rows]] for rows in space.ordinary]
        else:
            price = 0 if arm == "zero_price" else prices[arm][space.pair]
            # Give all arms the same deterministic tie rule below the 12th decimal,
            # so numerical differences between LP vertices cannot change exact ties.
            rank = np.argsort(-np.round(space.proxy-price, 12), kind="stable")
            order = [remaining[g] for g in rank]
        picked = np.concatenate(order)[:EXTRA[-1]]
        assert len(np.unique(picked)) == EXTRA[-1] and not np.any(paid[picked])
        proposals[arm] = picked
    return proposals


def compare(delta):
    a = np.asarray(delta)
    rng = np.random.default_rng(83157)
    means = rng.choice(a,size=(10000,len(a)),replace=True).mean(axis=1)
    return dict(mean=float(a.mean()), CI95=np.quantile(means,[.025,.975]).tolist(),
                first_wins=int(sum(a>1e-12)), ties=int(sum(np.abs(a)<=1e-12)), second_wins=int(sum(a< -1e-12)))


def main():
    faiss.omp_set_num_threads(1)
    reference_file = HERE/"lazy-pricing.json"
    reference = json.loads(reference_file.read_text())
    allx, labels, years, train, _ = ivf.load()
    allx /= np.linalg.norm(allx, axis=1)[:,None]
    x = np.ascontiguousarray(allx[train])
    m = ivf.Matcher(np.unique(labels[train],return_inverse=True)[1],np.unique(years[train],return_inverse=True)[1],train)
    directory = ivf.Directory(x, m)
    assert directory.fit_assignment_hash == reference["index"]["assignment_sha256_i32le"]
    data = []
    for ref in reference["queries"]:
        qid = ref["qid"]
        q = allx[qid]
        space = directory.open(q)
        seen = checkpoint(space, m, x, q, space.pilot()[0])
        seen_hash = digest(seen)
        assert seen_hash == ref["runs"]["always"][str(START)]["ordered_rows_sha256"]
        paid = np.zeros(len(x),dtype=bool)
        paid[seen] = True
        remaining = [block[~paid[block]] for block in space.rows]
        scores = np.full(len(x),np.nan)
        scores[seen] = np.einsum("ij,j->i",x[seen],q,optimize=False)
        seen_best = m.primal(scores, seen)[1]
        profile = visible_profile(space, remaining, m.a*m.b)
        prices, audit = choose_prices(m, scores, seen, profile, seen_best)
        picks = propose(space, remaining, paid, prices)
        # Only now reveal scores of the proposed rows; the full scan below is evaluation-only.
        full_best = m.primal(np.einsum("ij,j->i",x,q,optimize=False))[1]
        assert abs((full_best-seen_best)/K-ref["runs"]["always"][str(START)]["regret"]) < 1e-12
        runs = {}
        for arm, picked in picks.items():
            values = scores.copy()
            values[picked] = np.einsum("ij,j->i", x[picked], q, optimize=False)
            runs[arm] = {}
            for n in EXTRA:
                winners, achieved = m.primal(values, np.r_[seen,picked[:n]])
                runs[arm][str(n)] = dict(gain=(achieved-seen_best)/K, regret=(full_best-achieved)/K,
                                         result_corpus_ids=train[winners].tolist(), proposed_row_sha256=digest(picked[:n]))
        overlap = {a+" vs "+b: {str(n):len(set(picks[a][:n]) & set(picks[b][:n])) for n in EXTRA}
                   for a,b in combinations(ARMS, 2)}
        data.append(dict(qid=qid, checkpoint_sha256=seen_hash, pre_regret=(full_best-seen_best)/K,
                         seen_optimum=seen_best, full_optimum=full_best, audit=audit, overlap=overlap, runs=runs))
    summary = {}
    for n in map(str,EXTRA):
        methods = {arm:{k:float(np.mean([d["runs"][arm][n][k] for d in data])) for k in ("gain","regret")}
                   for arm in ARMS}
        paired = {}
        for a,b in combinations(ARMS,2):
            name = a+" vs "+b
            delta = [d["runs"][a][n]["gain"]-d["runs"][b][n]["gain"] for d in data]
            overlaps = [d["overlap"][name][n] for d in data]
            paired[name] = dict(gain_difference=compare(delta), mean_common_rows=float(np.mean(overlaps)),
                                different_sets=sum(v != int(n) for v in overlaps))
        summary[n] = dict(methods=methods,paired=paired)
    spread = [d["audit"]["max_geometry_price"]["pair_contrast"]-d["audit"]["min_geometry_price"]["pair_contrast"] for d in data]
    out = dict(data_source=reference["dataset"], archive_sha256=reference["dataset_sha256"], sampling=reference["sampling"],
               reference=reference_file.name, reference_sha256=hashlib.sha256(reference_file.read_bytes()).hexdigest(),
               assignment_sha256=directory.fit_assignment_hash, task=reference["task"], checkpoints=len(data),start=START,additional=EXTRA,
               mean_pre_regret=float(np.mean([d["pre_regret"] for d in data])),
               design="Start each query on its exact archived ordered 1024 rows from always-repriced IVF. From this point four arms take remaining rows in descending centroid-minus-price order, price fixed for the entire intervention, rounded to 12 decimals before stable sublist order. Zero-price controls for this sublist tie order. Ordinary IVF uses centroid-ranked coarse lists and paper ID order within each list. Both geometry arms use the same 32 available lists.",
               secondary_lp="On the primary exact matching-dual optimal face minimize or maximize sum_p w_p*(u_a+v_b+lambda). w is the pair-frequency contrast between the 512 best remaining geometry-only rows and all remaining pool rows. A coarse-score tie crossing rank 512 shares its weight fractionally. Counts use directory list lengths and paid IDs. Sum(w)=0 removes any common price translation. No unobserved exact scores or fitted weights. Both extrema fix the same primary objective. The old scored rows admitted a K+1 matching on every query, so lambda is bounded below by that matching's score minus best_K and above by best_K/K; all feasible optimal u,v are bounded.",
               scoring="First nominate all five arms; then score the 256/512-row prefixes and compute exact matching on old+new rows. Gains and regret are divided by ten. Full corpus scores only establish regret. Timings are not evaluated. This is a single intervention, not dynamic feedback or a full-corpus optimality certificate.",
               paired_uncertainty="Paired query bootstrap, 10000 resamples seed 83157, unadjusted exploratory 95% percentile intervals.",
               max_objective_error=max(d["audit"][arm]["objective_error"] for d in data for arm in d["audit"]),
               max_paid_row_violation=max(d["audit"][arm]["max_violation"] for d in data for arm in d["audit"]),
               queries_with_contrast_range_above_tol=sum(v>TOL for v in spread),mean_contrast_range=float(np.mean(spread)),
               summary=summary,queries=data)
    (HERE/"optimal-face.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k not in ("queries","summary")},indent=2))
    for n, v in summary.items():
        print(n, v["methods"], v["paired"]["min_geometry_price vs max_geometry_price"])


if __name__ == "__main__":
    main()
