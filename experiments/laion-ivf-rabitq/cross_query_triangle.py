"""CPU test of minimum-distance triangle certificates for scan sharing, run from repository root."""
import json
from pathlib import Path

import numpy as np

from batch_shared_probes import read_geometry

root = Path(__file__).resolve().parents[2]
data = root / "build/laion-ivf"
out = root / "build/anns-cross-feedback/cross-query-triangle.json"
sizes, rotation, centers, labels = read_geometry(data)
queries = np.load(data / "data/query.npy")
truth = np.load(data / "data/truth.npy")
base = np.load(data / "data/base.npy", mmap_mode="r")
ranks = np.argsort(np.square(centers).sum(1) - 2 * ((queries @ rotation) @ centers.T),
                   axis=1, kind="stable")[:, :32]
q = queries.astype(np.float64)
closest = np.asarray(base[truth], dtype=np.float64)
r10 = np.linalg.norm(q[:, None, :] - closest, axis=2).max(axis=1)
qnorm = np.linalg.norm(q, axis=1)
qdist = np.sqrt(np.maximum(0, qnorm[:, None]**2 + qnorm[None, :]**2 - 2 * (q @ q.T)))
np.fill_diagonal(qdist, np.inf)
# Sort by label once to obtain every row for any list as needed. Sample actual vectors
# at regular positions to bound the full-list minimum from ABOVE.
point_ids = np.argsort(labels, kind="stable")
indptr = np.concatenate(([0], np.cumsum(sizes)))
samples = np.array([point_ids[indptr[c] + np.linspace(0, sizes[c]-1, 16, dtype=int)]
                    for c in range(len(sizes))])
witnesses = np.asarray(base[samples], dtype=np.float64)
sample_min = np.empty((len(q), 8))
exact_min = {}
for p in range(len(q)):
    sample_min[p] = np.linalg.norm(witnesses[ranks[p, :8]] - q[p], axis=2).min(axis=1)

def min_exact(p, c):
    key = (p, c)
    if key not in exact_min:
        candidates = base[point_ids[indptr[c]:indptr[c + 1]]].astype(np.float64)
        exact_min[key] = float(np.linalg.norm(candidates - q[p], axis=1).min())
    return exact_min[key]

def stats(v):
    keys = ["min", "p05", "p50", "p95", "max"]
    return dict(zip(keys, np.quantile(v, [0, .05, .5, .95, 1]).tolist()))

def evaluate(order):
    seen = set()
    opt = set()
    confirm = set()
    n = n_possible = n_true = 0
    gap = []
    pd = []
    for group in np.reshape(order, (-1, 32)):
        joins = {}
        for p in group:
            for rank, c in enumerate(ranks[p, :8]):
                joins.setdefault(c, []).append((int(p), rank))
        for i in group:
            for c in ranks[i, 8:32]:
                for p, rank in joins.get(c, []):
                    assert p != i
                    n += 1
                    seen.add((i, c))
                    delta = qdist[i, p]
                    pd.append(delta)
                    margin = sample_min[p, rank] - delta - r10[i]
                    gap.append(margin)
                    # Include borderline cases in the more expensive exact check.
                    if margin >= -1e-10:
                        opt.add((i,c))
                        n_possible += 1
                        if min_exact(p,c) - delta > r10[i] + 1e-10:
                            confirm.add((i,c))
                            n_true += 1
    return dict(queried=len(order), potential_optional_query_cells=len(order)*24,
                exposed_unique_query_cells=len(seen), tested_receiver_pivot_cells=n,
                optimistic_pass_pairs=n_possible, optimistic_pass_unique=len(opt),
                exact_certified_pairs=n_true, exact_certified_unique=len(confirm),
                optimistic_margin=stats(gap), pivot_receiver_L2=stats(pd))

left = np.ones(len(q), dtype=bool)
sim_order = []
while np.any(left):
    anchor = int(np.flatnonzero(left)[0])
    left[anchor] = False
    near = np.flatnonzero(left)
    nearest = near[np.argsort(qdist[anchor, near], kind="stable")[:31]]
    left[nearest] = False
    sim_order += [anchor] + nearest.tolist()
report = dict(archive="build/laion-ivf/data", queries=len(q), dimension=q.shape[1],
              base_rows=len(base), lists=len(sizes), batch_size=32, witnesses_per_list=16,
              source_primary_ranks=[1,8], candidate_primary_ranks=[9,32],
              certificate="min_x_in_cell ||pivot-x|| - ||query-pivot|| > exact corpus kth radius",
              oracle_note="Exact kth radii from corpus truth used only for a favorable offline ceiling. Online kth distance over a candidate subset is no smaller. Witness minima upper-bound true pivot minima and may only reject the existence of a certificate. Every optimistic pass gets a full-list minimum recomputation.",
              grouping_note="Nearest-anchor batches group by distance without labels, keeping the first still-unassigned row as anchor and adding its nearest 31 remaining rows. They can reorder all 1024 arrivals and incur no measured latency; no inference of a real workload.",
              query_L2_norm=stats(qnorm), base_witness_L2_norm=stats(np.linalg.norm(witnesses,axis=2).ravel()),
              corpus_10th_L2=stats(r10), nearest_other_query_in_1024_L2=stats(qdist.min(1)),
              evaluations=dict(archive_order=evaluate(np.arange(len(q))), nearest_anchor_batch=evaluate(sim_order)),
              exact_pivot_cell_minima_computed=len(exact_min))
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print(json.dumps(report["evaluations"], indent=2))
