"""Exact sums of cold-window senses for a single layout per fixed windowing."""
from collections import defaultdict
from math import ceil
from pathlib import Path

import networkx as nx
import numpy as np

from ivf_matching import DATA


def pair_savings(rows):
    signatures = defaultdict(int)
    for window, row in enumerate(rows):
        mask = 1 << window
        for v in set(map(int, row)):
            signatures[v] |= mask
    groups = defaultdict(list)
    for v, signature in signatures.items():
        groups[signature].append(v)
    pairs = []
    odd = []
    for mask, group in groups.items():
        pairs.extend(zip(group[::2], group[1::2]))
        if len(group) % 2:
            odd.append((group[-1], mask))
    # Two identical signatures s can always be paired: exchanging their former
    # partners a,b costs nothing since |s|+|a&b| >= |s&a|+|s&b| pointwise.
    graph = nx.Graph()
    for i, (u, sig_u) in enumerate(odd):
        for v, sig_v in odd[:i]:
            overlap = (sig_u & sig_v).bit_count()
            if overlap:
                graph.add_edge(u, v, weight=overlap)
    pairs.extend(nx.max_weight_matching(graph, weight="weight"))
    layout = {v: v for v in signatures}
    for u, v in pairs:
        layout[u] = layout[v] = min(u, v)
    return sum((signatures[u] & signatures[v]).bit_count() for u,v in pairs), layout


if __name__ == "__main__":
    a = np.load(DATA / "candidates-rabitq7-p1024-test.npz")["ids"][:, :16]
    for batch in (1, 16, 128, 1024):
        rows = a.reshape(-1, batch*16)
        current = sum(len(set(row//2)) for row in rows)
        individual_reads = sum(len(set(row)) for row in rows)
        lower = sum(ceil(len(set(row))/2) for row in rows)
        savings, layout = pair_savings(rows)
        optimal = individual_reads - savings
        assert lower <= optimal <= current
        assert optimal == sum(len({layout[v] for v in row}) for row in rows)
        if batch == 128:
            vectors = np.unique(rows)
            np.savez_compressed(Path(__file__).with_name("ivf_batch128_pairing.npz"),
                                vectors=vectors, page=[layout[v] for v in vectors])
        print(batch, current, optimal, lower, (current-optimal)/current)
