"""Build and use a static per-posting-list union of 32-row bitmap words."""
from pathlib import Path

import numpy as np


def encode(positions, offsets, lists_per_chunk=512):
    """Return word records, original→packed list boundaries, and a lookup directory."""
    positions = np.asarray(positions)
    offsets = np.asarray(offsets)
    if positions.ndim != 1 or offsets.ndim != 1 or not len(offsets):
        raise ValueError("expected flat postings and list boundaries")
    if offsets[0] != 0 or offsets[-1] != len(positions) or np.any(np.diff(offsets.astype(np.int64)) < 0):
        raise ValueError("invalid list boundaries")
    if lists_per_chunk < 1 or len(positions) > np.iinfo(np.int32).max:
        raise ValueError("invalid chunk size or posting count")
    if len(positions) and (positions.min() < 0 or positions.max() >= 30_000_000):
        raise ValueError("position outside the LAION 30M layout")
    offsets = np.asarray(offsets, dtype=np.int32)
    packed_offsets = np.zeros(len(offsets), dtype=np.int32)
    chunks = []
    for first in range(0, len(offsets)-1, lists_per_chunk):
        last = min(first+lists_per_chunk, len(offsets)-1)
        starts = offsets[first:last+1] - offsets[first]
        block = np.array(positions[offsets[first]:offsets[last]], dtype=np.uint32, copy=True)
        if not len(block):
            packed_offsets[first+1:last+1] = packed_offsets[first]
            continue
        # Sort in private host memory. Posting order used by the scorer stays intact.
        for lo, hi in zip(starts[:-1], starts[1:]):
            block[lo:hi].sort()
        words = block >> 5
        boundaries = np.r_[True, words[1:] != words[:-1]]
        boundaries[starts[starts < len(block)]] = True
        ids = np.flatnonzero(boundaries)
        data = np.empty((len(ids), 2), dtype=np.uint32)
        data[:, 0] = words[ids]
        data[:, 1] = np.bitwise_or.reduceat(np.uint32(1) << (block & 31), ids)
        packed_offsets[first:last+1] = packed_offsets[first] + np.searchsorted(ids, starts)
        chunks.append(data)
    entries = np.concatenate(chunks) if chunks else np.empty((0,2), dtype=np.uint32)
    buckets = np.searchsorted(offsets[1:], np.arange(0,len(positions),512), side="right").astype(np.int32)
    return entries, packed_offsets, buckets


class WordIndex:
    def __init__(self, positions, offsets):
        import cupy as cp
        entries, packed, buckets = encode(positions, offsets)
        self.source_offsets = cp.asarray(offsets, dtype=cp.int32)
        self.packed_offsets = cp.asarray(packed)
        self.buckets = cp.asarray(buckets)
        self.entries = cp.asarray(entries)
        self.device_bytes = sum(buffer.nbytes for buffer in
                                (self.source_offsets,self.packed_offsets,self.buckets,self.entries))
        self.mark_words = cp.RawKernel(Path(__file__).with_suffix(".cu").read_text(),
                                       "mark_indexed_words", options=("-std=c++17",))

    def mark(self, meta, bits):
        if len(meta):
            self.mark_words((len(meta),), (256,), (meta, self.source_offsets, self.buckets,
                                                  self.packed_offsets, self.entries, bits))


def build(pos_host, offsets_host):
    return WordIndex(pos_host, offsets_host)
