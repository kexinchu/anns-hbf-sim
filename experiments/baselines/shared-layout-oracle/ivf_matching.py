"""Exact two-vectors-per-page oracle for a shared layout, cold per query."""
import itertools
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "hbf-anns-gate1-2026-11-12"


def solve(rows):
    graph = nx.Graph()
    for row in rows:
        ids = sorted(set(map(int, row)))
        graph.add_nodes_from(ids)
        for u, v in itertools.combinations(ids, 2):
            weight = graph.get_edge_data(u, v, {}).get("weight", 0)
            graph.add_edge(u, v, weight=weight + 1)

    pairs = []
    for nodes in nx.connected_components(graph):
        pairs.extend(nx.max_weight_matching(graph.subgraph(nodes), weight="weight"))
    weight = sum(graph[u][v]["weight"] for u, v in pairs)
    layout = {i: min(u, v) for u, v in pairs for i in (u, v)}
    return layout, weight


def summarize(rows, layout):
    natural = [len({int(v) // 2 for v in row}) for row in rows]
    packed = [len({layout.get(int(v), int(v)) for v in row}) for row in rows]
    return sum(natural), sum(packed), dict(sorted(Counter(packed).items()))


if __name__ == "__main__":
    rows = np.load(DATA / "candidates-rabitq7-p1024-test.npz")["ids"][:, :16]
    layout, weight = solve(rows)
    vectors = np.unique(rows)
    pages = np.asarray([layout.get(int(v), int(v)) for v in vectors])
    np.savez_compressed(Path(__file__).with_name("ivf_pairing.npz"),
                        vectors=vectors, page=pages)
    before, after, histogram = summarize(rows, layout)
    assert after == sum(map(len, rows)) - weight
    print("cold natural, optimal, saved, page-count histogram:", before, after, weight, histogram)
    train = np.load(DATA / "candidates-rabitq7-p1024-tune.npz")["ids"][:, :16]
    learned, _ = solve(train)
    # Physically complete the unseen portion of a train-only layout by pairing
    # remaining ids in natural order. Pairing is independent of test inputs.
    remaining = (i for i in range(2_000_000) if i not in learned)
    for u, v in zip(remaining, remaining, strict=True):
        learned[v] = u
    print("train-only pairing plus natural filler, evaluated on test:", summarize(rows, learned))
