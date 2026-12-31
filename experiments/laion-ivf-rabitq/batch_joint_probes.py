"""Evaluate active, shared IVF list opening on held-out LAION queries at matched batch cost."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from batch_shared_probes import BATCH, read_geometry

FIXED = 10
PREFIX = 6
CEILING = 40
SCORE_PRICE = 0.25
BINS = 8
PRIOR_COUNT = 32
FIELDS = ("top10_coverage", "fraction_with_all_10", "loaded_rows", "scored_rows", "cost")


def route(queries, rotation, centers):
    d2 = np.square(centers).sum(1) - 2 * ((queries @ rotation) @ centers.T)
    lists = np.argsort(d2, kind="stable")[:, :CEILING]
    nearest = np.take_along_axis(d2, lists, axis=1)
    return lists, nearest - nearest[:, :1]


def fit_gains(gaps, targets):
    # Expected true top-10 items per list, conditional on its centroid rank and
    # distance gap to the nearest centroid. Shrink sparse bins to the rank mean.
    edges, gains = [], []
    for rank in range(CEILING):
        cuts = np.quantile(gaps[:, rank], np.arange(1, BINS) / BINS)
        bins = np.searchsorted(cuts, gaps[:, rank], side="right")
        counts = np.bincount(bins, minlength=BINS)
        hits = np.bincount(bins, weights=targets[:, rank], minlength=BINS)
        edges.append(cuts)
        gains.append((hits + PRIOR_COUNT * targets[:, rank].mean()) / (counts + PRIOR_COUNT))
    return edges, gains


def predict_gains(model, gaps):
    edges, gains = model
    return np.column_stack([gains[r][np.searchsorted(edges[r], gaps[:, r], side="right")]
                            for r in range(CEILING)])


def costs(plan, cells, sizes, score_price=SCORE_PRICE):
    selected = cells[plan]
    loaded = int(sizes[np.unique(selected)].sum())
    scored = int(sizes[selected].sum())
    return loaded, scored, loaded + score_price * scored


def choose(policy, cells, value, sizes, budget, score_price=SCORE_PRICE):
    prefix = np.broadcast_to(np.arange(CEILING) < PREFIX, cells.shape)
    opened = np.zeros(len(sizes), dtype=bool)
    opened[cells[prefix]] = True
    row_cost = sizes[cells]

    def price_plan(price):
        score_surplus = value - price * score_price * row_cost
        if policy == "independent":
            # Independent routing, with identical learned gains and physical
            # de-duplication in the budget, even if another query opens the list.
            return prefix | (score_surplus > price * row_cost)
        offers = np.where(prefix, 0.0, np.maximum(0.0, score_surplus))
        if policy == "passive":
            funded = opened
        elif policy == "single_sponsor":
            support = np.zeros(len(sizes))
            np.maximum.at(support, cells.ravel(), offers.ravel())
            funded = opened | (support > price * sizes)
        else:
            support = np.bincount(cells.ravel(), weights=offers.ravel(), minlength=len(sizes))
            funded = opened | (support > price * sizes)
        return prefix | ((offers > 0) & funded[cells])

    # A higher price can only remove query/list pairs. Each decision uses
    # query geometry, the calibrated gain estimator, and list sizes.
    lower = 0.0
    upper = float(np.max(value / (score_price * row_cost))) + 1e-12
    if costs(price_plan(lower), cells, sizes, score_price)[2] <= budget:
        upper = lower
    else:
        for _ in range(36):
            price = (lower + upper) / 2
            if costs(price_plan(price), cells, sizes, score_price)[2] > budget:
                lower = price
            else:
                upper = price
    plan = price_plan(upper)
    assert costs(plan, cells, sizes, score_price)[2] <= budget
    new = ~opened & (np.bincount(cells[plan], minlength=len(sizes)) > 0)
    individual = np.zeros(len(sizes))
    largest_offer = np.where(plan & ~prefix, np.maximum(0.0, value - upper * score_price * row_cost), 0.0)
    np.maximum.at(individual, cells.ravel(), largest_offer.ravel())
    jointly_funded = new & (individual <= upper * sizes)
    return plan, int(new.sum()), int(jointly_funded.sum())


def summarize(records, boot):
    result = {}
    for name, values in records.items():
        data = np.array(values)
        mean = data.mean(axis=0)
        entry = dict(zip(FIELDS, mean.tolist()))
        if name != "fixed":
            for reference in ("fixed", "independent", "single_sponsor", "passive"):
                if name != "joint" and reference != "fixed":
                    continue
                delta = data - np.asarray(records[reference])
                interval = np.quantile(delta[boot].mean(axis=1), (.025, .975), axis=0)
                entry["paired_minus_" + reference] = {
                    field: dict(delta=float(delta[:, j].mean()), ci95=interval[:, j].tolist())
                    for j, field in enumerate(FIELDS)}
        result[name] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sizes, rotation, centers, labels = read_geometry(args.archive)
    training = args.archive / "graph-v1"
    test = args.archive / "data"
    train_q = np.load(training / "query.npy")
    train_t = np.load(training / "truth.npy")
    test_q = np.load(test / "query.npy")
    assert len(train_q) == 4096 and len(test_q) == 1024
    fingerprints = lambda arr: {hashlib.sha256(row.tobytes()).digest() for row in arr}
    assert not (fingerprints(train_q) & fingerprints(test_q))
    train_cells, train_gaps = route(train_q, rotation, centers)
    true_cells = labels[train_t]
    target = (train_cells[:, :, None] == true_cells[:, None, :]).sum(axis=2)
    model = fit_gains(train_gaps, target)
    test_cells, test_gaps = route(test_q, rotation, centers)
    test_gains = predict_gains(model, test_gaps)

    decisions = []
    opening_stats = []
    for first in range(0, len(test_q), BATCH):
        cells = test_cells[first:first+BATCH]
        gains = test_gains[first:first+BATCH]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, cells.shape)
        budget = costs(fixed, cells, sizes)[2]
        plans = {"fixed": fixed}
        stats = {}
        for policy in ("independent", "passive", "single_sponsor", "joint"):
            plans[policy], new, pooled = choose(policy, cells, gains, sizes, budget)
            stats[policy] = dict(new_cells=new, collectively_funded=pooled)
        decisions.append(plans)
        opening_stats.append(stats)

    # Holdout truth is first opened after the entire test plan has been fixed.
    test_truth = np.load(test / "truth.npy")
    hits = (test_cells[:, :, None] == labels[test_truth][:, None, :]).sum(axis=2)
    records = {policy: [] for policy in decisions[0]}
    for batch, plans in enumerate(decisions):
        rows = slice(batch * BATCH, (batch+1) * BATCH)
        for name, plan in plans.items():
            recovered = (hits[rows] * plan).sum(axis=1)
            loaded, scored, bill = costs(plan, test_cells[rows], sizes)
            records[name].append([recovered.mean()/10, (recovered == 10).mean(),
                                  loaded/BATCH, scored/BATCH, bill/BATCH])
    rng = np.random.default_rng(41029)
    boot = rng.integers(len(decisions), size=(4000, len(decisions)))
    totals = {name: {field: sum(b[name][field] for b in opening_stats)
                     for field in ("new_cells", "collectively_funded")}
              for name in opening_stats[0]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(
        training="graph-v1 4096", test="data 1024", query_order="archive", batch=BATCH, fixed_nprobe=FIXED,
        mandatory_prefix=PREFIX, maximum_rank=CEILING, gap_bins=BINS, rank_prior_count=PRIOR_COUNT,
        model="expected true top-10 hits per query/list, native centroid rank and rank-conditional distance gap",
        objective="loaded_rows + 0.25 * scored_rows, per batch cap = physically deduplicated fixed plan",
        units="reported cost, rows and coverage are per query; no wall time or measured bandwidth",
        seed=41029, bootstrap_draws=4000, opened_over_all_batches=totals, metrics=summarize(records, boot),
        batches=records), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
