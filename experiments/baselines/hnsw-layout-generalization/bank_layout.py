"""Capacity-constrained bank placement fitted exclusively to training expansions.

The greedy objective penalizes overlapping live intervals beyond two buffers,
then simultaneous same-bank demands and channel traffic. Every query shares this
mapping. Unobserved pages fill remaining bank slots in natural page order.
"""
from collections import defaultdict
import numpy as np


def fit_banks(traces, vector_page, banks=256, channels=16, slots=2):
    n_pages = int(np.max(vector_page)) + 1
    intervals = defaultdict(list)
    appearances = defaultdict(list)
    offset = 0
    for query in traces:
        local = defaultdict(list)
        for wave_index, wave in enumerate(query):
            for page in {int(vector_page[v]) for v in wave}:
                local[page].append(offset + wave_index)
        for page, points in local.items():
            appearances[page].extend(points)
            intervals[page].extend(range(points[0], points[-1] + 1))
        offset += len(query)
    # Sparse occurrence lists index dense bank occupancy, avoiding a quadratic
    # pairwise conflict graph for large frontiers and long page lifetimes.
    live = np.zeros((offset, banks), dtype=np.int16)
    demand = np.zeros((offset, banks), dtype=np.int16)
    channel_demand = np.zeros((offset, channels), dtype=np.int16)
    assigned = np.zeros(banks, dtype=np.int32)
    capacity = n_pages // banks + (np.arange(banks) < n_pages % banks)
    mapping = np.full(n_pages, -1, dtype=np.int16)
    pages = sorted(appearances, key=lambda p: (-len(appearances[p]), -len(intervals[p]), p))
    for page in pages:
        uses = np.asarray(appearances[page], dtype=np.int32)
        span = np.asarray(intervals[page], dtype=np.int32)
        bank_conflicts = demand[uses].sum(axis=0, dtype=np.int32)
        channel_conflicts = channel_demand[uses].sum(axis=0, dtype=np.int32)
        # A bank needs a free slot when a new page arrives while prior pages
        # remain live. Minimize excess occupancy without requiring zero overlap.
        live_conflicts = np.maximum(live[span] - (slots - 1), 0).sum(axis=0, dtype=np.int32) if len(span) else 0
        score = live_conflicts * 1000.0 + bank_conflicts * 100.0 + np.tile(channel_conflicts, banks // channels)
        score += assigned / np.maximum(capacity, 1)
        score[assigned >= capacity] = np.inf
        bank = int(np.argmin(score))
        assert np.isfinite(score[bank])
        mapping[page] = bank
        assigned[bank] += 1
        demand[uses, bank] += 1
        channel_demand[uses, bank % channels] += 1
        if len(span):
            live[span, bank] += 1
    # Fit uses no test data, and gives unseen pages a balanced deterministic map.
    remaining = capacity - assigned
    available = np.concatenate([np.flatnonzero(remaining > slot) for slot in range(int(remaining.max()))]) if remaining.max() else np.empty(0, dtype=np.int32)
    missing = np.flatnonzero(mapping < 0)
    assert len(missing) == len(available)
    mapping[missing] = available
    assert np.array_equal(np.bincount(mapping, minlength=banks), capacity)
    return mapping
