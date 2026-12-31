"""Count when two high-ranked token cells occur separately but never in the same document."""
import hashlib
import json
from collections import Counter

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from group_bounds import pair_columns, partitions
from ivf_bounds import NITER, NTRAIN, TRAIN_SEED, unit
from scifact_oracle import HERE, ROOT

CACHE = ROOT / "build/anns-maxsim-discovery"
NQUERY = 16


def cell_index(docs, count):
    # Reuse the calibrated 256-cell assignment. For 512, repeat the same recipe
    # in memory without changing the original index or using query vectors.
    path = CACHE / f"ivf-{count}-spherical-v1.npz"
    if path.exists():
        with np.load(path) as z:
            return z["ids"], z["centers"], "shared cached assignment"
    sample_ids = np.random.default_rng(TRAIN_SEED).choice(len(docs), NTRAIN, replace=False)
    sample = unit(docs[sample_ids].astype(np.float32))
    init = np.random.default_rng(TRAIN_SEED + 1).choice(NTRAIN, count, replace=False)
    centers = sample[init].copy()
    for _ in range(NITER):
        labels = (sample @ centers.T).argmax(axis=1)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, sample)
        empty = np.all(sums == 0, axis=1)
        sums[empty] = centers[empty]
        centers = unit(sums)
    cells = np.empty(len(docs), dtype=np.int32)
    for lo in range(0, len(docs), 8192):
        batch = docs[lo:lo+8192].astype(np.float32)
        cells[lo:lo+len(batch)] = (batch @ centers.T).argmax(axis=1)
    return cells, centers, "same spherical Lloyd recipe recomputed in memory"


def stats(x):
    return dict(min=int(np.min(x)), median=float(np.median(x)), max=int(np.max(x)),
                mean=float(np.mean(x)))


def add(counter, prefix, eligible, cooccur):
    counter[prefix + "_both_present"] += int(np.count_nonzero(eligible))
    counter[prefix + "_incompatible"] += int(np.count_nonzero(eligible & ~cooccur))


def check_group(packed, query_cells, left, right, disjoint, check):
    used, ranks = np.unique(query_cells.ravel(), return_inverse=True)
    ranks = ranks.reshape(query_cells.shape)
    vectors = packed[used]
    # Each bit position in a row is one document in this group. A single token
    # can supply evidence to multiple query positions, so same-cell pairs count.
    joint = np.any((vectors[:, None, :] & vectors[None, :, :]) != 0, axis=2)
    one = np.diag(joint)
    if check is not None:
        for i, j in zip(range(len(used)), range(len(used)-1, -1, -1), strict=True):
            assert joint[i, j] == np.any(check[:, used[i]] & check[:, used[j]])

    a = ranks[left, :, None]
    b = ranks[right, None, :]
    both = one[a] & one[b]
    possible = joint[a, b]
    distinct = a != b
    alternatives = np.ones((4, 4), dtype=bool)
    alternatives[0, 0] = False
    c = Counter()
    head = both[:, 0, 0]
    compatibility = possible[:, 0, 0]
    c["top1_total"] = len(head)
    c["top1_same_cell"] = int(np.count_nonzero(a[:, 0, 0] == b[:, 0, 0]))
    add(c, "top1", head, compatibility)
    add(c, "top1_distinct", head & distinct[:,0,0], compatibility)
    add(c, "disjoint_top1", head & disjoint, compatibility)
    add(c, "other_15", both & alternatives, possible)
    add(c, "other_15_distinct", both & alternatives & distinct, possible)
    # Among the globally best four cells, choose each token's best *present*
    # cell independently, and check whether any compatible alternative survives.
    present = one[ranks]
    first = present.argmax(axis=1)
    pair_row = np.arange(len(left))
    eligible = present.any(axis=1)[left] & present.any(axis=1)[right]
    same_doc = possible[pair_row, first[left], first[right]]
    add(c, "best_individually_present_in_top4", eligible, same_doc)
    conflict = eligible & ~same_doc
    c["best_present_conflicts_with_any_compatible_alternative"] = int(
        np.count_nonzero(conflict & possible.any(axis=(1, 2))))
    # Repeated query positions and rank combinations count only once here.
    pair_a = np.minimum(a, b)
    pair_b = np.maximum(a, b)
    ids = np.unique((pair_a * len(used) + pair_b)[distinct & both])
    a2, b2 = np.divmod(ids, len(used))
    c["unique_distinct_top4_both_present"] = len(ids)
    c["unique_distinct_top4_incompatible"] = int(np.count_nonzero(~joint[a2, b2]))
    return c


def summarize(counter):
    out = dict(counter)
    for name in list(counter):
        if name.endswith("_both_present"):
            prefix = name.removesuffix("_both_present")
            out[prefix + "_incompatible_fraction"] = (
                counter[prefix + "_incompatible"] / counter[name] if counter[name] else None)
    return out


def run_count(docs, lens, queries, qlens, groups, count):
    cell, centers, origin = cell_index(docs, count)
    assert len(cell) == int(np.sum(lens)) and len(np.unique(cell)) == count
    owners = np.repeat(np.arange(len(lens)), lens)
    presence = np.zeros((len(lens), count), dtype=bool)
    presence[owners, cell] = True
    group_sizes = np.bincount(groups)
    levels = {"global": [np.arange(len(lens))],
              "semantic128": [np.flatnonzero(groups == g) for g in range(len(group_sizes))]}
    prepared = []
    storage = {}
    for label, members in levels.items():
        byte_total = 0
        groups_bits = []
        for ids in members:
            packed = np.packbits(presence[ids].T, axis=1, bitorder="little")
            assert np.array_equal(np.unpackbits(packed, axis=1, bitorder="little")[:, :len(ids)],
                                  presence[ids].T)
            byte_total += packed.nbytes
            groups_bits.append((packed, ids))
        storage[label] = dict(bitmap_payload_bytes=byte_total,
                              nonempty_groups=len(members),
                              documents_per_group=stats([len(ids) for ids in members]))
        prepared.append((label, groups_bits))

    by_level = {label: Counter() for label in (*levels, "semantic128_size32_to48")}
    by_query = []
    for qi in range(NQUERY):
        q = queries[qi, :qlens[qi]].astype(np.float32)
        rank = np.argsort(-(q.astype(np.float64) @ centers.astype(np.float64).T),
                          axis=1, kind="stable")[:, :4]
        left, right = np.triu_indices(len(q), 1)
        paired_positions = {tuple(sorted(p)) for p in pair_columns(q) if len(p) == 2}
        disjoint = np.array([(i, j) in paired_positions for i, j in zip(left, right)])
        assert int(disjoint.sum()) == len(q)//2
        local = Counter()
        for label, blocks in prepared:
            for g, (bitmap, ids) in enumerate(blocks):
                audit = presence[ids] if qi == 0 and g == 0 else None
                res = check_group(bitmap, rank, left, right, disjoint, audit)
                by_level[label].update(res)
                if label == "semantic128":
                    local.update(res)
                    if 32 <= len(ids) <= 48:
                        by_level["semantic128_size32_to48"].update(res)
        by_query.append({"query_index": qi, **{k: local[k] for k in (
            "top1_both_present", "top1_incompatible", "top1_distinct_both_present",
            "disjoint_top1_both_present", "disjoint_top1_incompatible",
            "other_15_both_present", "other_15_incompatible",
            "unique_distinct_top4_both_present", "unique_distinct_top4_incompatible")}})
    return dict(assignment=origin, token_cell_ids_sha256=hashlib.sha256(cell.tobytes()).hexdigest(),
                centroids_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),
                token_cells_per_document=stats(presence.sum(axis=1)),
                documents_per_token_cell=stats(presence.sum(axis=0)),
                token_vectors_per_cell=stats(np.bincount(cell)),
                storage=storage,
                groups_size32_to48=int(np.sum((group_sizes>=32) & (group_sizes<=48))),
                totals={k:summarize(v) for k,v in by_level.items()}, semantic128_per_query=by_query)


def main():
    faiss.omp_set_num_threads(1)
    with threadpool_limits(limits=1):
        groups = partitions(CACHE)["semantic_128"]
    oracle = json.loads((HERE / "scifact-oracle.json").read_text())
    docs = np.load(CACHE/"documents.npy", mmap_mode="r")
    lens = np.load(CACHE/"doclens.npy")
    queries = np.load(CACHE/"queries.npy")
    qlens = np.load(CACHE/"query_lens.npy")
    with threadpool_limits(limits=2):
        results = {str(n): run_count(docs, lens, queries, qlens, groups, n) for n in (256, 512)}
    report = dict(
        source=oracle["source"], model=oracle["model"], dataset=oracle["dataset"],
        documents=len(lens), tokens=len(docs),
        query_sample="Original release indices 0..15; all 32 model-emitted positions including expansions. This diagnostic does not use top-k truth.",
        index="Assign each document token to one spherical centroid. Train both granularities using the same 16,384 corpus tokens sampled with seed 20261213, 8 Lloyd iterations, initialization seed 20261214. Semantic groups come from group_bounds.partitions (128-way spherical Lloyd on normalized document means, seed 8187).",
        group_labels_sha256=hashlib.sha256(groups.tobytes()).hexdigest(),
        tests="Rank centroids by query-position dot product; fix global top four per position. For each unordered pair of distinct query positions, require at least one document separately occupies each cell, then test whether their packed document bitmaps have an empty intersection within the group. top1 uses rank 1/1, other_15 uses the other 15 rank pairs. Global and group denominators are separate. Same-cell pairs are always compatible when occupied. distinct filters them. disjoint_top1 uses the 16 least-similar disjoint pairs from group_bounds.py. unique_distinct deduplicates unordered cell pairs per query and group. Pooled tests share groups, documents and query positions; fractions are descriptive, not independent draws.",
        storage="Actual sum of NumPy packed uint8 array payload sizes (cells × ceil(docs per group / 8)). Semantic and global are alternative representations. Group layout uses one local bit position per document; no ID is needed for an existence query. A compact directory needs 129 uint32 offsets (516 bytes) if byte strides are derived from adjacent group lengths, exclusive of headers, centroids and document/token vectors. Python overhead and batch lookup temporaries excluded. Lookup uses two bitmap rows and a bitwise intersection. Per-query pair caching here batches these same operations.",
        limitations="All corpus documents are present, including already seen ones. An absent co-occurrence excludes this cell pair for a group, not the group nor a document from MaxSim top-k. Centroid preferences are not rigorous similarity bounds for member tokens. A single document may match either position through other cells. Results depend on the geometry and distribution of these 16 queries, corpus granularity, group size/partition, retained rank count, and pooling across repeated query expansions. No score effect, achieved pruning, latency, or index build amortization measured.",
        counts=results)
    (HERE/"cell-cooccurrence.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
