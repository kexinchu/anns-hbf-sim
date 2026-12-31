"""CPU-only counterfactual evaluation of SPANN prefixes on fixed routes."""
import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("build/tier30/spann")
BASE = Path("build/laion-ivf")
EXPERIMENT = Path("experiments/E002_adaptive-postings")
CONFIG = json.loads((EXPERIMENT / "configs/preregistered.json").read_text())
B = CONFIG["batch"]
K = 10


@dataclass
class Route:
    heads: np.ndarray
    active: np.ndarray
    distances: np.ndarray
    lengths: np.ndarray

    def __post_init__(self):
        self.n, self.width = self.heads.shape
        self.index = np.arange(self.n)
        self.costs = self.lengths[self.heads] * self.active
        self.prefix = cumulative(self.costs)
        self.batch_keys = self.heads.astype("i8") + (self.index // B)[:, None] * len(self.lengths)

    def physical(self, depth):
        selected = self.active & (np.arange(self.width) < depth[:, None])
        keys = np.unique(self.batch_keys[selected])
        batch, head = np.divmod(keys, len(self.lengths))
        return np.bincount(batch, self.lengths[head], minlength=self.n // B).astype("i8")


def cumulative(values):
    return np.pad(values.cumsum(1), ((0, 0), (1, 0)))


def true_hits(route, truth, membership, global_heads):
    pos = np.searchsorted(membership["ids"], truth)
    np.testing.assert_array_equal(membership["ids"][pos], truth)
    resident = membership["ids_that_are_heads"][pos]
    owners = membership["heads"][pos]
    in_heads = (truth[:, :, None] == global_heads[route.heads[:, :K]][:, None, :]).any(2)
    assert not np.any(in_heads & ~resident)
    active_ids = np.where(route.active, route.heads.astype("i4"), -2)
    match = (owners[..., None] == active_ids[:, None, None, :]).any(2)
    match &= ~resident[..., None]
    first = np.where(match.any(2), match.argmax(2) + 1, route.width + 1)
    first[in_heads] = 0
    hist = np.zeros((route.n, route.width + 2), "i4")
    np.add.at(hist, (route.index[:, None], first), 1)
    return hist[:, :-1].cumsum(1), first


def squared_distances(queries, selected, vectors):
    dist = np.empty(selected.shape, "f8")
    for i in range(0, len(queries), 32):
        rows = slice(i, i + 32)
        diff = vectors[selected[rows]].astype("f8") - queries[rows, None, :]
        dist[rows] = np.einsum("ijk,ijk->ij", diff, diff)
    if np.diff(dist, axis=1).min() < -2e-6:
        raise ValueError("Saved route and recomputed head scores disagree")
    return dist


def route_for(queries, selected, vectors, lengths, active=None):
    d = squared_distances(queries, selected, vectors)
    limit = d[:, :1] * CONFIG["cut_ratio"]
    valid = ((d <= limit) | (limit <= .1)) & (lengths[selected] > 0)
    if active is None:
        active = valid
    if np.any((valid != active) & (np.abs(d - limit) > 2e-6)):
        raise ValueError("GPU mask cannot be reconstructed")
    return Route(selected, active, d, lengths)


def features(route):
    d = route.distances
    closest, eighth, mid = (d[:, [i]] for i in (0, 7, 31))
    rank = np.broadcast_to(np.arange(1, route.width + 1), d.shape)
    log_rank = np.log(rank)
    page_log = np.log1p(route.costs)
    gap = d - closest
    relative = gap / np.maximum(d, 1e-5)
    columns = [log_rank, log_rank ** 2, rank, page_log, d, gap, relative,
               closest, eighth, mid, eighth - closest, mid - eighth,
               log_rank * closest, log_rank * eighth, log_rank * mid,
               log_rank * page_log, log_rank * relative]
    return np.stack(np.broadcast_arrays(*columns), axis=-1)


def fit(route, hits):
    # Counts of newly covered true neighbors at each active rank.
    raw = features(route)[route.active]
    center = raw.mean(0)
    scale = raw.std(0).clip(1e-9)
    x = np.column_stack([np.ones(len(raw)), (raw - center) / scale])
    y = np.diff(hits, axis=1)[route.active]
    penalty = np.eye(x.shape[1]) * CONFIG["ridge"]
    penalty[0, 0] = 0
    weights = np.zeros(x.shape[1])
    weights[0] = np.log(y.mean())

    def objective(w):
        z = x @ w
        return np.sum(np.exp(z) - y * z) + 0.5 * w @ penalty @ w

    for _ in range(100):
        mean = np.exp(x @ weights)
        grad = x.T @ (mean - y) + penalty @ weights
        if np.max(np.abs(grad)) < 1e-6:
            break
        hess = x.T @ (mean[:, None] * x) + penalty
        step = np.linalg.solve(hess, grad)
        size = 1
        while objective(weights - size * step) > objective(weights):
            size *= .5
            if size < 1e-10:
                raise ValueError("Poisson line search failed")
        weights -= size * step
    else:
        raise ValueError("Poisson optimizer did not converge")
    return dict(center=center.tolist(), scale=scale.tolist(), weights=weights.tolist())


def utility(route, model):
    x = (features(route) - model["center"]) / model["scale"]
    w = np.asarray(model["weights"])
    return cumulative(np.exp(w[0] + x @ w[1:]) * route.active)


def select(route, predicted, policy, value):
    if policy == "price":
        return (predicted - route.prefix * value).argmax(1)
    if policy == "cap":
        return (route.prefix <= value).sum(1) - 1
    raise ValueError(policy)


def calibrate(route, hits):
    model = fit(route, hits)
    predicted = utility(route, model)
    settings = []
    for policy in ("price", "cap"):
        for target in CONFIG["calibration_targets"]:
            # Search from the lowest-cost setting towards full reads.
            low, high = (1., 0.) if policy == "price" else (0., float(route.prefix.max()))
            for _ in range(50):
                value = (low + high) * .5
                depth = select(route, predicted, policy, value)
                if hits[route.index, depth].mean() / K < target:
                    low = value
                else:
                    high = value
            depth = select(route, predicted, policy, high)
            settings.append(dict(policy=policy, target=target, value=high,
                                 calibration_recall=hits[route.index, depth].mean() / K,
                                 calibration_pages=route.physical(depth).sum() / route.n))
    return dict(model=model, settings=settings, fixed_recall=(hits.mean(0) / K).tolist())


def oracle(route, hits):
    # Offline multiple-choice knapsack over the attainable hit counts 0..10.
    need = math.ceil(CONFIG["test_min_recall"] * route.n * K)
    inf = 10**12
    best = np.full(route.n * K + 1, inf, dtype="i8")
    best[0] = 0
    picks = np.zeros((route.n, len(best)), "u1")
    for i, row in enumerate(hits):
        updated = np.full_like(best, inf)
        for k in np.r_[0, np.flatnonzero(np.diff(row)) + 1]:
            gained = row[k]
            target = slice(gained, gained + K * i + 1)
            value = best[:K * i + 1] + route.prefix[i, k]
            improves = value < updated[target]
            picks[i, target][improves] = k
            np.minimum(updated[target], value, out=updated[target])
        best = updated
    goal = need + best[need:].argmin()
    objective = best[goal]
    assert objective < inf
    depth = np.empty(route.n, "i4")
    for i in reversed(range(route.n)):
        depth[i] = picks[i, goal]
        goal -= hits[i, depth[i]]
    assert goal == 0 and route.prefix[route.index, depth].sum() == objective
    return depth


def check_archive(route, first, truth, saved, rep):
    qslice = slice(rep * route.n, (rep + 1) * route.n)
    returned = saved["answers"][qslice]
    actual = (truth[:, :, None] == returned[:, None, :]).any(2)
    np.testing.assert_array_equal(actual, first <= route.width)
    b = route.n // B
    data = saved["data"][rep * b:(rep + 1) * b]
    np.testing.assert_array_equal(data[:, 1], np.arange(0, route.n, B))
    np.testing.assert_array_equal(data[:, 0], np.full(b, rep))
    np.testing.assert_array_equal(data[:, 2], actual.reshape(b, -1).sum(1))
    np.testing.assert_array_equal(data[:, 6], route.physical(np.full(route.n, route.width)))
    offsets = saved["offsets"]
    posting = saved["page_lists"]
    for i in range(b):
        start = rep * b + i
        q = slice(i * B, (i + 1) * B)
        heads = np.unique(route.heads[q][route.active[q]])
        np.testing.assert_array_equal(posting[offsets[start]:offsets[start+1]], heads)


def evaluate(queries, truth, membership, ids, vectors, lengths, width, trained, output):
    records = {}
    snapshots = {}
    archive = np.load(ROOT / "staged" / f"p{width}.npz")
    for rep in range(2):
        sl = slice(len(queries) * rep, len(queries) * (rep + 1))
        route = route_for(queries, archive["selected_heads"][sl], vectors,
                          lengths, archive["active"][sl])
        predicted = utility(route, trained["model"])
        decisions = {f"fixed_{p}":np.full(route.n, p) for p in range(width + 1)}
        for s in trained["settings"]:
            label = f'{s["policy"]}_{s["target"]:.3f}'
            decisions[label] = select(route, predicted, s["policy"], s["value"])
        hits, first = true_hits(route, truth, membership, ids)
        check_archive(route, first, truth, archive, rep)
        decisions["oracle"] = oracle(route, hits)
        snapshots[f"first_{rep}"] = first
        for name, depth in decisions.items():
            if name not in records:
                records[name] = []
            selected_hits = hits[route.index, depth]
            counts = route.physical(depth)
            work = route.prefix[route.index, depth]
            records[name].append(dict(depth=depth, hits=selected_hits, pages=counts, work=work))
    for name, rows in records.items():
        for key in rows[0]:
            snapshots[f"{name}_{key}"] = np.stack([r[key] for r in rows])
    np.savez_compressed(output / f"p{width}.npz", **snapshots)
    print(f"Verified both archived p{width} repetitions against GT, head requests and physical pages")


def main(output):
    query = np.load(BASE / "graph-v1/query.npy")[:1024]
    calib_q = np.load(BASE / "data/query.npy")[128:384]
    assert not ({q.tobytes() for q in query} & {q.tobytes() for q in calib_q})
    truth = np.load(BASE / "scale/data/30m.gt.npy")
    assert truth.shape == (1280, K)
    directory = np.load(ROOT / "directory.npz")
    lengths = np.diff(directory["offsets"])
    nbytes = directory["counts"].astype("i8") * CONFIG["record_bytes"]
    np.testing.assert_array_equal(lengths, (nbytes + CONFIG["page_bytes"] - 1) // CONFIG["page_bytes"])
    ids = directory["heads"]
    vectors = np.memmap(ROOT / "index/SPTAGHeadVectors.bin", "<f4", mode="r",
                        offset=8, shape=(len(ids), 512))
    membership = np.load(ROOT / "validation/gt_final.npz")
    calibration = np.load(ROOT / "validation/calibration_head_routes.npz")
    settings = {}
    for width in [CONFIG["primary_head_width"], CONFIG["sensitivity_head_width"]]:
        route = route_for(calib_q, calibration["rank"][:, :width], vectors, lengths)
        hits, _ = true_hits(route, truth[:256], membership, ids)
        settings[width] = calibrate(route, hits)
    (output / "frozen.json").write_text(json.dumps(settings, indent=2) + "\n")
    for width, trained in settings.items():
        evaluate(query, truth[256:], membership, ids, vectors, lengths, width, trained, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.output)
