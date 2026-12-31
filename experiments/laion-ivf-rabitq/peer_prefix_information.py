"""Is the actual cohort's mandatory IVF prefix more useful than historical list popularity?"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from batch_joint_probes import BATCH, CEILING, FIXED, PREFIX, SCORE_PRICE
from batch_joint_probes import costs, fit_gains, predict_gains, route
from batch_probe_price_events import choose_events
from batch_shared_probes import read_geometry


def ranked_plan(cells, gains, sizes, warm_probability, budget):
    """Rank optional probes, charging every admitted prefix its true deduplicated bill."""
    ids = cells[:, PREFIX:]
    priority = gains[:, PREFIX:] / (sizes[ids] * (SCORE_PRICE + 1.0 - warm_probability))
    order = np.argsort(-priority.ravel(), kind="stable")
    sorted_ids = ids.ravel()[order]
    ordered = priority.ravel()[order]
    prefix = np.broadcast_to(np.arange(CEILING) < PREFIX, cells.shape).copy()
    base_cost = costs(prefix, cells, sizes)[2]
    assert base_cost <= budget
    new_ids, first = np.unique(sorted_ids, return_index=True)
    reads = np.zeros(len(order), dtype=np.int64)
    new = ~np.isin(new_ids, cells[:, :PREFIX])
    reads[first[new]] = sizes[new_ids[new]]
    bills = base_cost + reads.cumsum() + SCORE_PRICE * sizes[sorted_ids].cumsum()
    # Accept or reject an entire group of equal priorities, as in the reference.
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(order) - 1]
    affordable = ends[(bills[ends] <= budget) & (ordered[ends] > 0)]
    count = int(affordable[-1]) + 1 if len(affordable) else 0
    optional = np.zeros(ids.size, dtype=bool)
    optional[order[:count]] = True
    prefix[:, PREFIX:] = optional.reshape(ids.shape)
    assert costs(prefix, cells, sizes)[2] == (bills[count - 1] if count else base_cost)
    return prefix


def inputs(corpus, root):
    if corpus == "laion":
        sizes, rotation, centers, labels = read_geometry(root)
        train, test = root / "graph-v1", root / "data"
        return (sizes, rotation, centers, labels, np.load(train / "query.npy"),
                np.load(test / "query.npy"), np.load(train / "truth.npy"),
                lambda: np.load(test / "truth.npy"))
    import faiss
    from sift_batch_joint_cpu import THREADS, coarse_geometry, vectors

    faiss.omp_set_num_threads(THREADS)
    centers, labels, sizes = coarse_geometry(
        vectors(root / "sift_base.fvecs", "<f4"), vectors(root / "sift_learn.fvecs", "<f4"))
    queries = vectors(root / "sift_query.fvecs", "<f4")
    truth = np.memmap(root / "sift_groundtruth.ivecs", dtype="<i4", mode="r").reshape(-1, 101)
    assert np.all(truth[:, 0] == 100)
    return (sizes, np.eye(128, dtype="f4"), centers, labels, queries[:4096],
            queries[-4096:], truth[:4096, 1:11], lambda: truth[-4096:, 1:11])


def evaluate(corpus, root, batch_size):
    sizes, rotation, centers, labels, train, test, train_truth, load_test_truth = inputs(corpus, root)
    assert not (set(map(bytes, train)) & set(map(bytes, test)))
    train_cells, gaps = route(train, rotation, centers)
    target = (train_cells[:, :, None] == labels[train_truth][:, None, :]).sum(2)
    model = fit_gains(gaps, target)
    cells, gaps = route(test, rotation, centers)
    gains = predict_gains(model, gaps)
    if batch_size < 1 or len(test) % batch_size or batch_size - 1 > len(train):
        raise ValueError("batch size must divide the evaluation set and allow distinct training senders")
    frequency = np.bincount(train_cells[:, :PREFIX].ravel(), minlength=len(sizes)) / len(train)
    prior = 1.0 - (1.0 - frequency) ** (batch_size - 1)
    placebo_rng = np.random.default_rng(72103)
    plan_batches = []
    for begin in range(0, len(cells), batch_size):
        c, g = cells[begin:begin+batch_size], gains[begin:begin+batch_size]
        optional = c[:, PREFIX:]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, c.shape)
        budget = costs(fixed, c, sizes)[2]
        warm = np.isin(optional, c[:, :PREFIX])
        plans = {name: ranked_plan(c, g, sizes, prob, budget) for name, prob in (
            ("independent", 0.0), ("half_prior", 0.5 * prior[optional]),
            ("popularity", prior[optional]), ("actual_prefix", warm))}
        reference = choose_events("independent", c, g, sizes, budget)[0]
        assert np.array_equal(reference, plans["independent"])
        plans["single_sponsor"] = choose_events("single_sponsor", c, g, sizes, budget)[0]
        for trial in range(8):
            # Each receiver sees the mandatory commitments of unrelated
            # training senders. Self-prefix lists never occur in its optional set.
            senders = placebo_rng.choice(len(train), batch_size - 1, replace=False)
            wrong = np.isin(optional, train_cells[senders, :PREFIX])
            plans[f"placebo_{trial}"] = ranked_plan(c, g, sizes, wrong, budget)
        assert all(costs(p, c, sizes)[2] <= budget for p in plans.values())
        plan_batches.append((budget, plans))

    truth = load_test_truth()
    hits = (cells[:, :, None] == labels[truth][:, None, :]).sum(2)
    metrics = {}
    names = list(plan_batches[0][1])
    for name in names:
        rows = []
        individual_hits = []
        for b, (budget, plans) in enumerate(plan_batches):
            sl = slice(b*batch_size, (b+1)*batch_size)
            p = plans[name]
            counts = (p * hits[sl]).sum(1)
            reads, scores, bill = costs(p, cells[sl], sizes)
            rows.append(dict(true_hits=int(counts.sum()), unique_rows=reads,
                             scored_rows=scores, bill=bill, budget=budget))
            individual_hits.extend(counts.tolist())
        metrics[name] = dict(hits=sum(individual_hits), fraction_all_ten=float(np.mean(
            np.array(individual_hits) == 10)), by_batch=rows, per_query_hits=individual_hits)
    rng = np.random.default_rng(62413)
    batches = len(plan_batches)
    sample = rng.integers(batches, size=(4000, batches))
    comparisons = {}
    for name in names:
        other = np.array(metrics[name]["per_query_hits"])
        diff = np.array(metrics["actual_prefix"]["per_query_hits"]) - other
        by_batch = diff.reshape(-1, batch_size).mean(1) * 10
        comparisons[name] = dict(delta_pp=float(by_batch.mean()),
            paired_batch_95_pp=np.quantile(by_batch[sample].mean(1), [.025, .975]).tolist(),
            better=int(np.sum(diff > 0)), worse=int(np.sum(diff < 0)))
    return dict(corpus=corpus, batch_size=batch_size, total_top10_items=int(truth.size), train_queries=len(train),
                evaluation_queries=len(test), centroid_hash=hashlib.sha256(centers.tobytes()).hexdigest(),
                means_and_counts=metrics, actual_prefix_minus=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["laion", "sift"])
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    args = parser.parse_args()
    result = evaluate(args.corpus, args.root, args.batch_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
