"""Measure the decision value of small, query-shared IVF list samples on held-out queries."""
import argparse
import json
from pathlib import Path

import numpy as np

from batch_joint_probes import BATCH, CEILING, FIXED, PREFIX, SCORE_PRICE, costs, fit_gains, predict_gains, route
from batch_prefix_feedback import incumbent_radius, squared_distances
from batch_probe_price_events import choose_events
from batch_shared_probes import read_geometry


PREVIEW = 32
SEED = 62917
N_SHUFFLES = 16


def peer_lists(cells):
    mask = np.zeros(cells.shape, dtype=bool)
    for start in range(0, len(cells), BATCH):
        block = cells[start:start + BATCH]
        mask[start:start + BATCH, PREFIX:] = np.isin(block[:, PREFIX:], block[:, :PREFIX])
    return mask


def sample_vectors(base, queries, labels, sizes, cells, eligible):
    rng = np.random.default_rng(SEED)
    order = np.argsort(labels, kind="stable")
    ends = np.r_[0, sizes.cumsum()]
    sampled = np.zeros(len(labels), dtype=bool)
    nearest = np.zeros(cells.shape, dtype=np.float32)
    rows, ranks = np.nonzero(eligible)
    groups = cells[rows, ranks]
    by_cell = np.split(np.argsort(groups, kind="stable"),
                       np.bincount(groups, minlength=len(sizes)).cumsum()[:-1])
    for cell, pairs in enumerate(by_cell):
        ids = rng.choice(order[ends[cell]:ends[cell + 1]], size=min(PREVIEW, sizes[cell]), replace=False)
        sampled[ids] = True
        if pairs.size:
            best = squared_distances(queries[rows[pairs]], base[ids]).min(axis=1)
            nearest[rows[pairs], ranks[pairs]] = best
    return nearest, sampled


def true_counts(cells, truth, labels, sampled):
    match = cells[:, :, None] == labels[truth][:, None, :]
    return match.sum(axis=2), (match & sampled[truth][:, None, :]).sum(axis=2)


def plan_with_preview(cells, gains, sizes, sampled, budget):
    """Each prefix opens once, sample scores are paid once, completions score the remainder."""
    prefix = np.broadcast_to(np.arange(CEILING) < PREFIX, cells.shape)
    available = np.zeros(len(sizes), dtype=bool)
    available[cells[prefix]] = True
    assert np.all(available[cells[sampled]]) and not np.any(sampled & prefix)
    # Tiny lists are exhausted by the preview; all of their sample scores have
    # been prepaid and their remaining utility is zero.
    preview_rows = np.minimum(PREVIEW, sizes[cells]) * sampled
    remaining = sizes[cells] - preview_rows
    prepaid = int(preview_rows.sum())
    gains = np.where(remaining > 0, gains, 0.)
    def decision(price):
        surplus = gains - price * SCORE_PRICE * remaining
        sponsors = np.zeros(len(sizes))
        np.maximum.at(sponsors, cells.ravel(), np.where(prefix, 0, surplus).ravel())
        funded = available | (sponsors > price * sizes)
        return prefix | ((surplus > 0) & funded[cells])

    def charge(mask):
        loads = sizes[np.unique(cells[mask])].sum()
        scores = remaining[mask].sum() + prepaid
        return loads + SCORE_PRICE * scores

    assert charge(prefix) <= budget
    low, high = 0., float(np.max(np.divide(gains, SCORE_PRICE * remaining, out=np.zeros_like(gains), where=remaining > 0))) + 1e-12
    for _ in range(42):
        mid = (low + high) * 0.5
        if charge(decision(mid)) > budget:
            low = mid
        else:
            high = mid
    plan = decision(high)
    assert charge(plan) <= budget
    return plan


def evaluate(base, train, test, train_truth, load_test_truth, rotation, centers, labels, sizes,
             corpus, scope):
    assert len(train) % BATCH == len(test) % BATCH == 0
    assert sizes.min() > 0
    queries = np.vstack([train, test])
    assert len({q.tobytes() for q in train} & {q.tobytes() for q in test}) == 0
    cells, gaps = route(queries, rotation, centers)
    eligible = peer_lists(cells)
    sample_min, sampled = sample_vectors(base, queries, labels, sizes, cells, eligible)
    radius = incumbent_radius(base, queries, cells, labels, sizes)
    best_center = np.square(queries @ rotation - centers[cells[:, 0]]).sum(axis=1)
    static_signal = radius[:, None] - (gaps + best_center[:, None])
    observed = radius[:, None] - sample_min
    n = len(train)
    train_hits, train_samples = true_counts(cells[:n], train_truth, labels, sampled)
    rankmodel = fit_gains(gaps[:n], train_hits)
    unobserved = predict_gains(rankmodel, gaps[n:])
    # Fit the remaining full-list reward, excluding already returned sample IDs.
    # Same number of parameters for centroid and sample features at each rank.
    # A within-stratum permutation holds rank, gap and coarse private margin fixed.
    rng = np.random.default_rng(SEED + 1)
    names = ["no_preview", "centroid", "observed"] + [f"shuffle_{i}" for i in range(N_SHUFFLES)]
    estimates = {name: unobserved.copy() for name in names}
    for r in range(PREFIX, CEILING):
        fit, test_pairs = eligible[:n, r], np.flatnonzero(eligible[n:, r])
        train_gap = np.searchsorted(rankmodel[0][r], gaps[:n, r][fit], side="right")
        test_gap = np.searchsorted(rankmodel[0][r], gaps[n:, r][test_pairs], side="right")
        residual = (train_hits[:, r] - train_samples[:, r])[fit]
        assert np.all(residual >= 0) and fit.any()
        prior = np.maximum(0., rankmodel[1][r] * (1. - PREVIEW / np.mean(sizes[cells[:n, r][fit]])))
        for name, signal in (("centroid", static_signal), ("observed", observed)):
            cuts = np.quantile(signal[:n, r][fit], [.25, .50, .75])
            fit_bin = np.searchsorted(cuts, signal[:n, r][fit], side="right")
            test_bin = np.searchsorted(cuts, signal[n:, r][test_pairs], side="right")
            key = 4 * train_gap + fit_bin
            m = 4 * len(prior)
            counts = np.bincount(key, minlength=m)
            sums = np.bincount(key, weights=residual, minlength=m)
            weights = (sums + 32 * np.repeat(prior, 4)) / (counts + 32)
            estimates[name][test_pairs, r] = weights[4 * test_gap + test_bin]
            if name == "centroid":
                static_stratum = 4 * test_gap + test_bin
            else:
                strata = [np.flatnonzero(static_stratum == k) for k in np.unique(static_stratum)]
                for i in range(N_SHUFFLES):
                    placebo = test_bin.copy()
                    for indices in strata:
                        placebo[indices] = rng.permutation(test_bin[indices])
                    estimates[f"shuffle_{i}"][test_pairs, r] = weights[4 * test_gap + placebo]

    test_cells, preview = cells[n:], eligible[n:]
    plans = {name: [] for name in names}
    for start in range(0, len(test), BATCH):
        ix = slice(start, start + BATCH)
        c = test_cells[ix]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, c.shape)
        budget = costs(fixed, c, sizes)[2]
        for name in names:
            g = estimates[name][ix]
            if name == "no_preview":
                plan = choose_events("single_sponsor", c, g, sizes, budget)[0]
            else:
                plan = plan_with_preview(c, g, sizes, preview[ix], budget)
            plans[name].append(plan)

    # All test actions are now fixed. Every condition with previews keeps their direct hits.
    hits, preview_hits = true_counts(test_cells, load_test_truth(), labels, sampled)
    exact = {}
    for name, batches in plans.items():
        p = np.vstack(batches)
        direct = 0 if name == "no_preview" else ((~p & preview) * preview_hits).sum(axis=1)
        exact[name] = (p * hits).sum(axis=1) + direct
        assert np.all(exact[name] <= 10)
    draws = rng.integers(len(test) // BATCH, size=(4000, len(test) // BATCH))
    def contrast(left, right):
        delta = left - right
        per_batch = delta.reshape(-1, BATCH).mean(axis=1) * 10
        return {"delta_hits": float(delta.sum()), "delta_pp": float(per_batch.mean()),
                "paired_batch_ci95_pp": np.quantile(per_batch[draws].mean(axis=1), [.025, .975]).tolist()}
    shuffled = np.mean([exact[f"shuffle_{i}"] for i in range(N_SHUFFLES)], axis=0)
    report = dict(corpus=corpus, fit=n, test=len(test), batch=BATCH, seed=SEED, sample_rows=PREVIEW,
                  scope=scope,
                  peers="Own ranks 7..40 matching any peer's mandatory first six lists; one fixed uniform sample/list.",
                  preview_pairs=int(preview.sum()), extra_sample_scores=int(np.minimum(PREVIEW, sizes[test_cells])[preview].sum()),
                  direct_truth_ids_in_previews=int((preview * preview_hits).sum()),
                  hit_counts={name: int(scores.sum()) for name, scores in exact.items()},
                  feedback_vs_centroid=contrast(exact["observed"], exact["centroid"]),
                  feedback_vs_permutation_mean=contrast(exact["observed"], shuffled),
                  feedback_vs_no_preview=contrast(exact["observed"], exact["no_preview"]),
                  feedback_improved_vs_centroid=int((exact["observed"] > exact["centroid"]).sum()),
                  feedback_worse_vs_centroid=int((exact["observed"] < exact["centroid"]).sum()),
                  queries_with_changed_probe_plan=int(np.any(np.vstack(plans["observed"]) !=
                                                             np.vstack(plans["centroid"]), axis=1).sum()),
                  shuffle_control="16 permutations only among eligible pairs of matched rank, gap bin and static-margin bin; held-out truth excluded.",
                  per_batch_hits={name: scores.reshape(-1, BATCH).sum(axis=1).tolist() for name, scores in exact.items()})
    if sizes.min() <= PREVIEW:
        report["small_lists"] = dict(count=int((sizes <= PREVIEW).sum()), min_list=int(sizes.min()),
                                     preview_pairs=int((preview & (sizes[test_cells] <= PREVIEW)).sum()),
                                     handling="Preview all available rows at actual score cost; no remainder.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sift-reference", type=Path,
                        help="Use the original SIFT coarse geometry and input hashes in this JSON.")
    args = parser.parse_args()
    if args.sift_reference is None:
        sizes, rotation, centers, labels = read_geometry(args.archive)
        base = np.load(args.archive / "data/base.npy", mmap_mode="r")
        train = np.load(args.archive / "graph-v1/query.npy")
        test = np.load(args.archive / "data/query.npy")
        assert (len(train), len(test)) == (4096, 1024) and sizes.min() > PREVIEW
        report = evaluate(base, train, test, np.load(args.archive / "graph-v1/truth.npy"),
                          lambda: np.load(args.archive / "data/truth.npy"), rotation, centers,
                          labels, sizes, "LAION 1M",
                          "Reused evaluation queries; exact ID coverage; logical read+score budget only. No service timings.")
    else:
        import hashlib
        import faiss
        from sift_batch_joint_cpu import THREADS, coarse_geometry, digest, vectors

        reference = json.loads(args.sift_reference.read_text())
        faiss.omp_set_num_threads(THREADS)
        paths = {k: args.archive / f"sift_{k}.{ext}" for k, ext in
                 (("learn", "fvecs"), ("base", "fvecs"), ("query", "fvecs"), ("groundtruth", "ivecs"))}
        hashes = {key: digest(path) for key, path in paths.items()}
        assert hashes == reference["hashes"] and faiss.__version__ == reference["faiss"]
        base = vectors(paths["base"], "<f4")
        query = vectors(paths["query"], "<f4")
        centers, labels, sizes = coarse_geometry(base, vectors(paths["learn"], "<f4"))
        center_sha = hashlib.sha256(centers.tobytes()).hexdigest()
        label_sha = hashlib.sha256(labels.tobytes()).hexdigest()
        assert center_sha == reference["centroids_sha256"] and label_sha == reference["labels_sha256"]
        assert query.shape == (10000, 128)
        train, test = query[:4096], query[4096:5888]
        past = reference["test_query_range"]
        assert past[0] >= 5888 and len(test) == 1792
        query_hashes = lambda rows: {hashlib.sha256(row.tobytes()).digest() for row in rows}
        assert not (query_hashes(test) & query_hashes(query[past[0]:past[1]]))
        truth = np.memmap(paths["groundtruth"], dtype="<i4", mode="r").reshape(10000, 101)
        assert (truth[:, 0] == 100).all()
        report = evaluate(base, train, test, truth[:4096, 1:11], lambda: truth[4096:5888, 1:11],
                          np.eye(128, dtype="float32"), centers, labels, sizes, "TexMex SIFT1M",
                          "Previously unused standard queries; official top-10 ID coverage with original tie handling, logical read+score budget only. No service timings.")
        report["inputs"] = dict(source=str(args.archive), hashes=hashes, centroids_sha256=center_sha,
                                labels_sha256=label_sha, faiss=faiss.__version__, cpu_threads=THREADS,
                                train_query_range=[0, 4096], test_query_range=[4096, 5888],
                                earlier_test_range=past, batches=len(test) // BATCH)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
