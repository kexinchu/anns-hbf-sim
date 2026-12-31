"""Test whether a mandatory six-list scan informs remaining list choices at matched batch cost."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from batch_joint_probes import BATCH, BINS, CEILING, FIXED, PREFIX, PRIOR_COUNT, choose, costs, fit_gains, predict_gains, route
from batch_shared_probes import read_geometry


NEIGHBORS = 10
CONTEXT_BINS = 4
SEED = 41029
FIELDS = ("coverage", "all_10", "loaded_rows", "scored_rows", "cost")


def squared_distances(queries, vectors):
    q_norm = np.einsum("ij,ij->i", queries, queries)
    v_norm = np.einsum("ij,ij->i", vectors, vectors)
    return np.maximum(0, q_norm[:, None] + v_norm[None, :] - 2 * (queries @ vectors.T))


def incumbent_radius(base, queries, cells, labels, sizes):
    """Return each query's exact tenth distance over all rows in its six prefix lists."""
    packed_order = np.argsort(labels, kind="stable")
    ends = np.r_[0, np.cumsum(sizes)]
    qid = np.repeat(np.arange(len(queries)), PREFIX)
    prefix = cells[:, :PREFIX].ravel()
    by_list = np.argsort(prefix, kind="stable")
    query_groups = np.split(qid[by_list], np.cumsum(np.bincount(prefix, minlength=len(sizes)))[:-1])
    best = np.full((len(queries), NEIGHBORS), np.inf, dtype=np.float32)
    for cell, rows in enumerate(query_groups):
        if not len(rows):
            continue
        vectors = base[packed_order[ends[cell]:ends[cell+1]]]
        scores = squared_distances(queries[rows], vectors)
        candidates = np.concatenate((best[rows], scores), axis=1)
        best[rows] = np.partition(candidates, NEIGHBORS-1, axis=1)[:, :NEIGHBORS]
    radius = best.max(axis=1)
    assert np.isfinite(radius).all()
    # Independent check with direct coordinate differences and corpus-ID membership.
    for row in np.linspace(0, len(queries)-1, 12, dtype=int):
        subset = base[np.isin(labels, cells[row, :PREFIX])]
        direct = np.square(subset - queries[row]).sum(axis=1)
        np.testing.assert_allclose(radius[row], np.partition(direct, NEIGHBORS-1)[NEIGHBORS-1],
                                   rtol=2e-5, atol=3e-6)
    return radius


def conditional_gains(base_model, train_gaps, test_gaps, train_context, test_context, train_hits):
    """Condition on four training-set context bins and shrink toward rank/gap gains."""
    cuts = np.quantile(train_context, np.arange(1, CONTEXT_BINS) / CONTEXT_BINS)
    train_bin = np.searchsorted(cuts, train_context, side="right")
    test_bin = np.searchsorted(cuts, test_context, side="right")
    edges, base_gains = base_model
    prediction = predict_gains(base_model, test_gaps)
    for rank in range(PREFIX, CEILING):
        gap_bin = np.searchsorted(edges[rank], train_gaps[:, rank], side="right")
        key = gap_bin * CONTEXT_BINS + train_bin
        shape = BINS, CONTEXT_BINS
        count = np.bincount(key, minlength=BINS * CONTEXT_BINS).reshape(shape)
        hits = np.bincount(key, weights=train_hits[:, rank], minlength=count.size).reshape(shape)
        gain = (hits + PRIOR_COUNT * base_gains[rank][:, None]) / (count + PRIOR_COUNT)
        test_gap_bin = np.searchsorted(edges[rank], test_gaps[:, rank], side="right")
        prediction[:, rank] = gain[test_gap_bin, test_bin]
    return prediction, cuts


def plan_all(cells, estimates, sizes):
    decisions = {name: [] for name in estimates}
    bills = {name: [] for name in estimates}
    for start in range(0, len(cells), BATCH):
        idx = slice(start, start + BATCH)
        block = cells[idx]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, block.shape)
        budget = costs(fixed, block, sizes)[2]
        for name, gains in estimates.items():
            plan, _, _ = choose("single_sponsor", block, gains[idx], sizes, budget)
            decisions[name].append(plan)
            bills[name].append(np.array(costs(plan, block, sizes)) / BATCH)
    return {k: np.concatenate(v) for k, v in decisions.items()}, bills


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sizes, rotation, centers, labels = read_geometry(args.archive)
    base = np.load(args.archive / "data/base.npy", mmap_mode="r")
    train = np.load(args.archive / "graph-v1/query.npy")
    test = np.load(args.archive / "data/query.npy")
    assert (len(train), len(test), len(base), BATCH) == (4096, 1024, 1_000_000, 32)
    assert base.dtype == train.dtype == test.dtype == np.float32
    fingerprint = lambda q: {hashlib.sha256(v.tobytes()).digest() for v in q}
    assert not fingerprint(train) & fingerprint(test)
    queries = np.concatenate((train, test))
    train_cells, train_gaps = route(train, rotation, centers)
    test_cells, test_gaps = route(test, rotation, centers)
    cells = np.concatenate((train_cells, test_cells))
    train_truth = np.load(args.archive / "graph-v1/truth.npy")
    assert train_truth.shape == (len(train), NEIGHBORS)
    train_hits = (train_cells[:, :, None] == labels[train_truth][:, None, :]).sum(axis=2)
    model = fit_gains(train_gaps, train_hits)
    estimates = {"rank_gap": predict_gains(model, test_gaps)}
    radius = incumbent_radius(base, queries, cells, labels, sizes)
    # The static control uses equal model capacity and no vector rows.
    nearest_center_d2 = np.square(queries @ rotation - centers[cells[:, 0]]).sum(axis=1)
    contexts = {"prefix_radius": radius, "nearest_centroid": nearest_center_d2}
    thresholds = {}
    for name, feature in contexts.items():
        estimates[name], cuts = conditional_gains(model, train_gaps, test_gaps, feature[:len(train)],
                                                  feature[len(train):], train_hits)
        thresholds[name] = cuts.tolist()
    plans, bills = plan_all(test_cells, estimates, sizes)
    # The held-out top-10 file is consulted only after all plans are fixed.
    truth = np.load(args.archive / "data/truth.npy")
    assert truth.shape == (len(test), NEIGHBORS)
    hits = (test_cells[:, :, None] == labels[truth][:, None, :]).sum(axis=2)
    recovered = {name: (hits * plan).sum(axis=1) for name, plan in plans.items()}
    batches = len(test) // BATCH
    measured = {}
    for name, scores in recovered.items():
        per_batch = scores.reshape(batches, BATCH)
        measured[name] = np.column_stack((per_batch.mean(axis=1) / NEIGHBORS, (per_batch == NEIGHBORS).mean(axis=1),
                                          np.asarray(bills[name])))
    boot = np.random.default_rng(SEED).integers(batches, size=(4000, batches))
    contrasts = {}
    for name, control in (("prefix_radius", "rank_gap"), ("prefix_radius", "nearest_centroid"),
                          ("nearest_centroid", "rank_gap")):
        delta = recovered[name] - recovered[control]
        difference = measured[name] - measured[control]
        interval = np.quantile(difference[boot].mean(axis=1), [.025, .975], axis=0)
        contrasts[f"{name}_minus_{control}"] = dict(
            better=int((delta > 0).sum()), unchanged=int((delta == 0).sum()), worse=int((delta < 0).sum()),
            pairs_added=int((plans[name] & ~plans[control]).sum()), pairs_removed=int((plans[control] & ~plans[name]).sum()),
            metrics={field: dict(mean=float(difference[:, j].mean()), ci95=interval[:, j].tolist())
                     for j, field in enumerate(FIELDS)})
    test_prefix_rows = sizes[test_cells[:, :PREFIX]].sum(axis=1)
    report = dict(method="single_sponsor", split="original graph-v1 4096 fit; data 1024 test, original order",
                  note="The LAION holdout has been examined in prior experiments. All decisions fix the six-list prefix, cost model and four context bins. The cost proxy charges all selected rows at 0.25 per score; real FP32 prefix fetch, top-k formation, and a two-stage scheduling barrier have not been timed.",
                  context_definition="tenth smallest exact FP32 squared L2 distance among all corpus rows of the first six IVF lists",
                  context_cuts_from_training=thresholds, gain_prior=PRIOR_COUNT, rank_gap_bins=BINS,
                  batch=BATCH, n_batches=batches, ceiling=CEILING, prefix=PREFIX, fixed_budget_nprobe=FIXED, bootstrap_seed=SEED,
                  cost="unique loaded rows per batch + 0.25 * query-list scored rows; fixed-nprobe-10 cap",
                  prefix_scored_rows_per_query=test_prefix_rows.mean(), prefix_coverage=(hits[:, :PREFIX].sum(axis=1)/10).mean(),
                  metrics={name: dict(zip(FIELDS, data.mean(axis=0))) for name, data in measured.items()},
                  contrasts=contrasts, per_query=dict(prefix_radius=radius[len(train):].tolist(),
                      nearest_centroid=nearest_center_d2[len(train):].tolist(),
                      recovered_top10={name: value.tolist() for name, value in recovered.items()}),
                  batch_records={name: data.tolist() for name, data in measured.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"metrics": report["metrics"], "contrasts": contrasts}, indent=2))

if __name__ == "__main__":
    main()
