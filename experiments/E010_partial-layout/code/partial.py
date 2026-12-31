"""E010. Deterministic, query-independent partial replication of SPANN lists.

pos[record] addresses an original vector slot, inverse[slot] gives its ID.
All copy plans consist of whole pages (4 FP16x512 vectors per page).
"""
import numpy as np


def plans(pos, offsets, extra):
    """Return record IDs in append order, with nested prefixes for smaller budgets."""
    if extra < 0 or extra % 4 or pos.ndim != 1 or pos.dtype != np.int32:
        raise ValueError("need an int32 position vector and whole extra pages")
    offsets = np.asarray(offsets, dtype=np.int64)
    lengths = np.diff(offsets)
    if offsets.ndim != 1 or offsets[0] or offsets[-1] != len(pos) or np.any(lengths < 0):
        raise ValueError("offsets must be a nondecreasing directory with sentinel")
    out = {name: np.empty(extra, np.int32) for name in ("singleton", "prefix", "dense")}
    used = dense = 0
    # All placements use exactly the same head priority without touching the queries.
    for h in np.argsort(-lengths, kind="stable"):
        if used == extra and dense == extra:
            break
        lo, hi = int(offsets[h]), int(offsets[h + 1])
        if dense < extra:
            take = min(extra - dense, (hi - lo) // 4 * 4)
            out["dense"][dense:dense + take] = np.arange(lo, lo + take, dtype=np.int32)
            dense += take
        if used < extra:
            _, first, count = np.unique(pos[lo:hi] // 4, return_index=True, return_counts=True)
            solo = np.sort(first[count == 1])
            take = min(extra - used, len(solo) // 4 * 4)
            out["singleton"][used:used + take] = lo + solo[:take]
            out["prefix"][used:used + take] = np.arange(lo, lo + take, dtype=np.int32)
            used += take
    if used != extra or dense != extra:
        raise ValueError(f"insufficient copyable rows for {extra} additional slots")
    return out


def apply_plan(pos, inverse, selected):
    """Append one physical copy per selected record, preserving the complete base."""
    if inverse.dtype != np.int32 or inverse.ndim != 1 or len(inverse) % 4 or len(selected) % 4:
        raise ValueError("need page-aligned int32 vectors")
    new_pos = pos.copy()
    new_inverse = np.concatenate((inverse, inverse[pos[selected]]))
    new_pos[selected] = np.arange(len(inverse), len(new_inverse), dtype=np.int32)
    return new_pos, new_inverse


def build(pos, inverse, offsets, pct):
    """Return independent int32 arrays (new_pos, new_inverse) for a percentage of base slots."""
    if pct not in (0, 5, 10, 20):
        raise ValueError("pct must be 0, 5, 10, or 20")
    extra = (len(inverse) * int(pct) // 100) // 4 * 4
    return apply_plan(pos, inverse, plans(pos, offsets, extra)["singleton"])
