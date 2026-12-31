"""Measure how secondary IVF assignments change one-hop graph discovery on LAION."""

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np

from graph_hbf_ab import ivf_file_arrays


PROBES = (4, 12, 40)
SEEDS = 3


def centroid_scores(vectors, rotation, centers):
    return cp.sum(centers * centers, axis=1) - 2 * ((vectors @ rotation) @ centers.T)


def assign_replicas(base, home, rotation, centers):
    # Use the stored primary assignment even if a centroid tie resolves differently.
    alternate = np.empty(len(home), dtype=np.int32)
    margin = np.empty(len(home), dtype=np.float64)
    for start in range(0, len(home), 8192):
        end = min(start + 8192, len(home))
        scores = centroid_scores(cp.asarray(base[start:end], dtype=cp.float64), rotation, centers)
        rows = cp.arange(end - start)
        columns = cp.asarray(home[start:end])
        primary = scores[rows, columns]
        scores[rows, columns] = cp.inf
        second = cp.argmin(scores, axis=1)
        alternate[start:end] = second.get()
        margin[start:end] = (scores[rows, second] - primary).get()
    return alternate, np.argsort(margin, kind="stable")


def list_seeds(base, queries, labels, rank, nlist):
    # Save the best three per list. Their union contains the exact global best three.
    ids = np.arange(len(base), dtype=np.int32)
    valid = ids[labels < nlist]
    grouped = valid[np.argsort(labels[valid], kind="stable")]
    sizes = np.bincount(labels[valid], minlength=nlist)
    offsets = np.r_[0, np.cumsum(sizes)]
    shape = (len(queries), max(PROBES), SEEDS)
    best_id = np.full(shape, -1, dtype=np.int32)
    best_d = np.full(shape, np.inf)
    gpu_queries = cp.asarray(queries, dtype=cp.float64)
    for cell in range(nlist):
        qids = np.flatnonzero(rank[:, cell] < max(PROBES))
        members = grouped[offsets[cell]:offsets[cell + 1]]
        k = min(SEEDS, len(members))
        if not k or not len(qids):
            continue
        x = cp.asarray(base[members], dtype=cp.float64)
        distances = cp.sum(x * x, axis=1) - 2 * (gpu_queries[qids] @ x.T)
        top = cp.argsort(distances, axis=1)[:, :k]
        target = (qids, rank[qids, cell], slice(0, k))
        best_id[target] = members[top.get()]
        best_d[target] = cp.take_along_axis(distances, top, axis=1).get()
    return best_id, best_d


def merge_seeds(parts, probes):
    ids = np.concatenate([part[0][:, :probes] for part in parts], axis=1)
    scores = np.concatenate([part[1][:, :probes] for part in parts], axis=1)
    ids = ids.reshape(len(ids), -1)
    order = np.lexsort((ids, scores.reshape(ids.shape)))
    seeds = np.empty((len(ids), SEEDS), dtype=np.int32)
    for i, row in enumerate(np.take_along_axis(ids, order, axis=1)):
        # The same ID can occur in primary and replica lists.
        unique = dict.fromkeys(int(x) for x in row if x >= 0)
        seeds[i] = list(unique)[:SEEDS]
    return seeds


def payload_frontier(base, queries, graph, truth, home, alternate, boundary_order, rank,
                     primary_best, sizes, code_record_bytes):
    # Fixed-width adjacency rows share implicit offsets. The alternate lists share an
    # equally sized directory across arms. Count all slots, including unused edge slots.
    budget = 128 * len(base)
    nlist = len(sizes)
    query_ids = np.arange(len(queries))[:, None]
    order = np.argsort(rank[:, :nlist], axis=1)
    results = []
    per_query = {}
    for degree in (0, 8, 16, 24, 32):
        edge_bytes = 4 * degree * len(base)
        copies = (budget - edge_bytes) // code_record_bytes
        replica = np.full(len(base), nlist, dtype=np.int32)
        selected = boundary_order[:copies]
        replica[selected] = alternate[selected]
        replica_sizes = np.bincount(replica, minlength=nlist + 1)
        parts = [primary_best]
        if copies:
            parts.append(list_seeds(base, queries, replica, rank, nlist))
        observations = {}
        for probes in PROBES:
            seeds = merge_seeds(parts, probes)
            neighbors = graph[seeds].astype(np.int64)
            assert np.all((neighbors >= 0) & (neighbors < len(base)))
            external = home[neighbors] != home[seeds, None]
            keep = external & (np.cumsum(external, axis=-1) <= degree)
            edges = np.where(keep, neighbors, len(base)).reshape(len(seeds), -1)
            visible = ((rank[query_ids, home[truth]] < probes) |
                       (rank[query_ids, replica[truth]] < probes))
            hits = visible | (edges[:, :, None] == truth[:, None, :]).any(axis=1)
            per_query[degree, probes] = hits.sum(axis=1)
            distinct = np.sort(edges, axis=1)
            first = np.ones_like(distinct, dtype=bool)
            first[:, 1:] = distinct[:, 1:] != distinct[:, :-1]
            nonpadding = distinct < len(base)
            safe_ids = np.minimum(distinct, len(base) - 1)
            fresh = (nonpadding & first & (rank[query_ids, home[safe_ids]] >= probes) &
                     (rank[query_ids, replica[safe_ids]] >= probes))
            cells = order[:, :probes]
            observations[probes] = dict(hits=int(hits.sum()), full_top10_queries=int(hits.all(1).sum()),
                                        primary_scan_rows_per_query=float(sizes[cells].sum(1).mean()),
                                        replica_scan_rows_per_query=float(replica_sizes[cells].sum(1).mean()),
                                        new_graph_scores_per_query=float(fresh.sum(1).mean()))
        results.append(dict(edge_slots_per_node=degree, replica_records=copies,
                            reserved_edge_bytes=edge_bytes, replica_bytes=copies * code_record_bytes,
                            observations=observations))
    rng = np.random.default_rng(77651)
    boot = rng.integers(len(queries), size=(2500, len(queries)), dtype=np.int32)
    for result in results:
        for probes, values in result["observations"].items():
            delta = per_query[result["edge_slots_per_node"], probes] - per_query[32, probes]
            values["coverage_delta_vs_32_edges_pp"] = float(10 * delta.mean())
            values["paired_query_bootstrap_95_pp"] = np.quantile(
                10 * delta[boot].mean(axis=1), [0.025, 0.975]).tolist()
    return dict(budget_bytes=budget, replica_record_bytes=code_record_bytes, edge_slot_bytes=4,
                policy="First external neighbors in archived adjacency order; fixed-width rows",
                allocations=results)


def audit(args):
    graph_dir = args.root / "graph-v1"
    sizes, ids, rotation, centers, signs, extra_codes, factors = ivf_file_arrays(
        args.root / "data/ivf1024-rabitq7.bin")
    # In the on-disk 7-bit layout, the 64-byte signs have 12 bytes of side data.
    code_record_bytes = signs.strides[0] + 12 + extra_codes.strides[0] + factors.strides[0] + ids.itemsize
    home = np.empty(len(ids), dtype=np.int32)
    home[ids] = np.repeat(np.arange(len(sizes)), sizes.astype(np.int64))
    base = np.load(args.root / "data/base.npy", mmap_mode="r")
    queries = np.load(args.root / args.queries / "query.npy")
    truth = np.load(args.root / args.queries / "truth.npy")
    graph = np.load(graph_dir / "graph.npy", mmap_mode="r")
    rotation, centers = (cp.asarray(x, dtype=cp.float64) for x in (rotation, centers))
    rank = np.argsort(np.argsort(centroid_scores(cp.asarray(queries, dtype=cp.float64),
                                                 rotation, centers).get(), kind="stable"), kind="stable")
    alternate, boundary_order = assign_replicas(base, home, rotation, centers)
    replica = np.full(len(home), len(sizes), dtype=np.int32)
    selected = boundary_order[:len(home) // 4]
    replica[selected] = alternate[selected]
    primary_best = list_seeds(base, queries, home, rank, len(sizes))
    replica_best = list_seeds(base, queries, replica, rank, len(sizes))
    qrows = np.arange(len(queries))
    rank = np.c_[rank, np.full(len(queries), len(sizes))]
    results = {}
    check_qids = np.linspace(0, len(queries) - 1, 12, dtype=int)
    for probes in PROBES:
        primary_seeds = merge_seeds([primary_best], probes)
        combined_seeds = merge_seeds([primary_best, replica_best], probes)
        for qid in check_qids:
            in_primary = rank[qid, home] < probes
            in_replica = rank[qid, replica] < probes
            for visible, observed in [(in_primary, primary_seeds), (in_primary | in_replica, combined_seeds)]:
                members = np.flatnonzero(visible)
                delta = base[members].astype(np.float64) - queries[qid]
                exact = np.lexsort((members, np.einsum("ij,ij->i", delta, delta)))
                assert np.array_equal(members[exact[:SEEDS]], observed[qid])
        seen = rank[qrows[:, None], home[truth]] < probes
        with_replica = seen | (rank[qrows[:, None], replica[truth]] < probes)

        def graph_hits(seeds):
            edges = graph[seeds].reshape(len(seeds), -1)
            return (edges[:, :, None] == truth[:, None, :]).any(axis=1)

        with_edge = seen | graph_hits(primary_seeds)
        frozen_union = with_edge | with_replica
        combined = with_replica | graph_hits(combined_seeds)
        gained = combined & ~frozen_union
        displaced = frozen_union & ~combined
        overlap = with_replica & with_edge & ~seen
        assert int(combined.sum() - with_replica.sum() - with_edge.sum() + seen.sum()) == (
            int(gained.sum()) - int(displaced.sum()) - int(overlap.sum()))
        results[probes] = dict(primary=int(seen.sum()), replica=int(with_replica.sum()),
                               edges=int(with_edge.sum()), combined=int(combined.sum()),
                               frozen_seed_union=int(frozen_union.sum()),
                               only_after_seed_change=int(gained.sum()),
                               lost_after_seed_change=int(displaced.sum()),
                               recovered_by_both_single_arms=int(overlap.sum()),
                               changed_seed_sets=int(np.any(np.sort(primary_seeds) !=
                                                            np.sort(combined_seeds), axis=1).sum()))
    frontier = payload_frontier(base, queries, graph, truth, home, alternate, boundary_order,
                                rank, primary_best, sizes, code_record_bytes)
    return dict(query_source=args.queries, queries=len(queries), truth_items=int(truth.size), seed_count=SEEDS,
                graph_degree=graph.shape[1], secondary_records=int((replica < len(sizes)).sum()),
                exact_direct_seed_checks_per_arm_per_probe=len(check_qids), results=results,
                fixed_extra_payload=frontier)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/laion-ivf"))
    parser.add_argument("--queries", choices=("graph-v1", "data"), default="graph-v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = json.dumps(audit(args), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(record)
    print(record, end="")
