"""Offline physical layout for a frozen base-layer HNSW search trace."""
from collections import defaultdict, deque
from pathlib import Path
import heapq
import json

import faiss
import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "Ideas/filtered-ann-geometric-predicate-screen-2026-11-04/data"
BANKS = 256


def trace_queries():
    x = np.load(DATA / "base.npy")
    queries = np.unique(np.load(DATA / "cases.npz")["q"], axis=0)
    index = faiss.read_index(str(DATA / "hnsw.index"))
    index.hnsw.efSearch = 32
    faiss.omp_set_num_threads(1)
    _, native = index.search(queries, 10)
    graph = index.hnsw
    neighbors = faiss.vector_to_array(graph.neighbors)
    offsets = faiss.vector_to_array(graph.offsets).astype(np.int64)
    levels = faiss.vector_to_array(graph.cum_nneighbor_per_level)
    traces = []
    for qid, query in enumerate(queries):
        scores = -np.einsum("ij,j->i", x, query)
        start = graph.entry_point
        for layer in range(graph.max_level, 0, -1):
            while True:
                row = neighbors[offsets[start]+levels[layer]:offsets[start]+levels[layer+1]]
                valid = row[row >= 0]
                if not len(valid):
                    break
                best = int(valid[np.argmin(scores[valid])])
                if scores[best] >= scores[start]:
                    break
                start = best
        frontier = [(scores[start], start)]
        results = [(-scores[start], start)]
        visited = {start}
        waves = [[start]]
        while frontier:
            score, node = heapq.heappop(frontier)
            if len(results) == 32 and score > -results[0][0]:
                break
            wave = []
            for neighbor in neighbors[offsets[node]:offsets[node]+64]:
                neighbor = int(neighbor)
                if neighbor < 0:
                    break
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                wave.append(neighbor)
                if len(results) < 32 or scores[neighbor] < -results[0][0]:
                    heapq.heappush(frontier, (scores[neighbor], neighbor))
                    heapq.heappush(results, (-scores[neighbor], neighbor))
                    if len(results) > 32:
                        heapq.heappop(results)
            waves.append(wave)
        answer = {item for _, item in sorted(results, key=lambda r: -r[0])[:10]}
        assert answer == set(native[qid]) == set(np.argsort(scores)[:10])
        traces.append(waves)
    return x.shape[0], traces


def optimum_pairing(n, traces):
    # Dummy padding is the final vector for an odd-sized corpus.
    masks = [0] * (n + n % 2)
    positions = [[] for _ in masks]
    for qid, query in enumerate(traces):
        for t, wave in enumerate(query):
            for i in wave:
                masks[i] |= 1 << qid
                positions[i].append(t)
    groups = defaultdict(list)
    for i, mask in enumerate(masks):
        groups[mask].append(i)
    pairs, odd = [], []
    for group in groups.values():
        group.sort(key=lambda i: tuple(positions[i]))
        if len(group) % 2:
            odd.append(group.pop())
        pairs.extend(zip(group[::2], group[1::2]))
    graph = nx.Graph()
    for ai, a in enumerate(odd):
        for b in odd[ai + 1:]:
            graph.add_edge(a, b, weight=(masks[a] ^ masks[b]).bit_count())
    pairs.extend(sorted(tuple(sorted(p)) for p in nx.min_weight_matching(graph)))
    assert sorted(v for pair in pairs for v in pair) == list(range(len(masks)))
    optimum = sum((masks[a] | masks[b]).bit_count() for a, b in pairs)
    return pairs, optimum


def color(n, pairs, traces):
    # Pages with interleaving lifetimes in a query are assigned distinct banks
    # where possible. This is sufficient to keep every repeated page resident.
    logical = {i: j for j, pair in enumerate(pairs) for i in pair}
    live_conflict = [set() for _ in pairs]
    wave_conflict = [set() for _ in pairs]
    for query in traces:
        times = defaultdict(list)
        for t, wave in enumerate(query):
            pages = {logical[i] for i in wave}
            for p in pages:
                times[p].append(t)
                wave_conflict[p].update(pages - {p})
        for p, visits in times.items():
            if len(visits) < 2:
                continue
            for t in range(visits[0], visits[-1] + 1):
                for i in query[t]:
                    other = logical[i]
                    if other != p:
                        live_conflict[p].add(other)
                        live_conflict[other].add(p)
    bank_of = {}
    slots = [[] for _ in range(BANKS)]
    for p in sorted(range(len(pairs)), key=lambda p: -len(live_conflict[p] | wave_conflict[p])):
        hard = [0] * BANKS
        soft = [0] * BANKS
        for neighbor in live_conflict[p]:
            if neighbor in bank_of:
                hard[bank_of[neighbor]] += 1
        for neighbor in wave_conflict[p]:
            if neighbor in bank_of:
                soft[bank_of[neighbor]] += 1
        bank = min((b for b in range(BANKS) if len(slots[b])*BANKS+b < len(pairs)),
                   key=lambda b: (hard[b], soft[b], len(slots[b]), b))
        bank_of[p] = bank
        slots[bank].append(p)
    actual_page = {p: t * BANKS + b for b in range(BANKS) for t, p in enumerate(slots[b])}
    return [actual_page[logical[i]] for i in range(n)]


def fifo_senses(trace, pages):
    total = 0
    for query in trace:
        cache = [deque(maxlen=2) for _ in range(BANKS)]
        for wave in query:
            for page in dict.fromkeys(pages[i] for i in wave):
                bank = cache[page % BANKS]
                if page not in bank:
                    bank.append(page)
                    total += 1
    return total


if __name__ == "__main__":
    n, traces = trace_queries()
    (HERE / "hns_trace.json").write_text(json.dumps(traces))
    pairs, optimum = optimum_pairing(n, traces)
    pages = color(n, pairs, traces)
    baseline = fifo_senses(traces, [i // 2 for i in range(n)])
    measured = fifo_senses(traces, pages)
    assert sorted(np.bincount(pages)) == sorted([2] * (n//2) + ([1] if n%2 else []))
    assert measured == optimum
    (HERE / "hns_layout.json").write_text(json.dumps(pages))
    print(dict(n=n, baseline=baseline, lower_bound=optimum, achieved=measured))
