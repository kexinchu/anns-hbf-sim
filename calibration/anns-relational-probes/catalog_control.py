"""Test how much of the fixed MovieLens task can be answered by two static indexes."""
import hashlib
import json

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from movielens import HERE, ROOT, csr, graph_and_queries, load_data, materialize_all
from tongyi_routing import embeddings


PREFIXES = (16, 32, 64, 128, 256, 512)
THRESHOLDS = (2, 8, 32, 128)


def pair_index(item_lists, user_count):
    ptr, users = csr(item_lists)
    graph = csr_matrix((np.ones(len(users), dtype=np.int32), users, ptr),
                       shape=(len(item_lists), user_count))
    n = len(item_lists)
    assert user_count < 2**16 and n < 2**16
    packed = np.empty(n * (n + 1) // 2, dtype=np.uint16)
    for lo in range(0, n, 128):
        rows = (graph[lo:lo + 128] @ graph.T).toarray()
        for i, row in enumerate(rows, lo):
            offset = i * (i + 1) // 2
            packed[offset:offset + i + 1] = row[:i + 1]
    return packed


def lookup(packed, seed, ids):
    high = np.maximum(seed, ids.astype(np.int64))
    low = np.minimum(seed, ids)
    return packed[high * (high + 1) // 2 + low]


def build_prefix(v):
    k = max(PREFIXES)
    prefix = np.empty((len(v), k), dtype=np.uint16)
    for lo in range(0, len(v), 128):
        sims = v[lo:lo + 128] @ v.T
        # Only the anchor is fixed when building the index. The query's seed is unknown.
        rows = np.arange(len(sims))
        sims[rows, lo + rows] = -np.inf
        prefix[lo:lo + len(rows)] = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return prefix


def main():
    movies, texts, ratings = load_data(ROOT / "build/anns-relational-probes/ml-1m.zip")
    users, items, pairs = graph_and_queries(movies, ratings)
    all_ids = np.arange(len(items))
    vectors, weights_sha = embeddings(texts, ROOT / "build/anns-cross-feedback/native-search-traces")
    v = vectors.astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    counts = pair_index(items, len(users))
    prefix = build_prefix(v)
    user_ptr, user_items = csr(users)
    item_ptr, item_users = csr(items)
    results = []
    digest = hashlib.sha256()
    for q, (_, seed, anchor) in enumerate(pairs):
        exact_counts, _ = materialize_all(seed, user_ptr, user_items, item_ptr, item_users)
        assert np.array_equal(lookup(counts, seed, all_ids), exact_counts)
        scores = v @ v[anchor]
        ordered = np.argsort(-scores, kind="stable")
        public_prefix = prefix[anchor]
        assert np.array_equal(ordered[ordered != anchor][:len(public_prefix)], public_prefix)
        prefix_counts = lookup(counts, seed, public_prefix)
        for m in THRESHOLDS:
            valid = exact_counts >= m
            valid[[seed, anchor]] = False
            gold = ordered[valid[ordered]][:10]
            positions = np.flatnonzero((prefix_counts >= m) & (public_prefix != seed))
            seed_impossible = len(items[seed]) < m
            enough = len(positions) >= 10
            if seed_impossible:
                assert len(gold) == 0
            if enough:
                assert np.array_equal(public_prefix[positions[:10]], gold)
            # If the prefix does not certify an answer, the full count row and
            # the original vectors suffice for an exact fallback, including short answers.
            remaining = all_ids[lookup(counts, seed, all_ids) >= m]
            remaining = remaining[(remaining != seed) & (remaining != anchor)]
            fallback = remaining[np.argsort(-(v[remaining] @ v[anchor]), kind="stable")[:10]]
            assert np.array_equal(fallback, gold)
            digest.update(np.asarray([q, m, len(gold), *gold], dtype="<i4").tobytes())
            results.append((m, len(gold), seed_impossible, int(positions[9] + 1) if enough else 0))
    rows = np.array(results, dtype=np.int64)
    baseline = json.loads((HERE / "movielens.json").read_text())
    assert digest.hexdigest() == baseline["validation"]["result_hash_zero_based_catalog_rows"]
    report = {
        "data": "Same 256 held-out actor templates and four thresholds as movielens.json",
        "model_weights_sha256": weights_sha,
        "movies": len(v),
        "validation": {"ordered_answers_including_short": len(rows), "answer_sha256": digest.hexdigest(),
                       "all_query_count_rows_equal_two_hop_enumeration": True},
        "index": {"full_symmetric_uint16_pair_counts_bytes_including_diagonal": counts.nbytes,
                  "uint16_geometry_prefix_bytes_by_length": {l: len(v) * l * 2 for l in PREFIXES},
                  "all_movie_pair_counts_built": True, "prefixes_built_for_all_anchors": True},
        "interpretation": "The two static indexes use only the catalog, the embedding model, and training-user relations. A 10th legal item in an exact prefix certifies the whole answer. Prefixes exclude the anchor, not the query's seed. Missing a 10th requires a fallback unless seed degree proves the answer empty. Payload excludes original vectors, arrays used during build, updates, and query overhead. No timing claim; arbitrary text anchors or cohort filters change index applicability.",
        "thresholds": {},
    }
    for m in THRESHOLDS:
        part = rows[rows[:, 0] == m]
        full = part[:, 1] == 10
        report["thresholds"][m] = {
            "all": len(part), "full_top10": int(sum(full)), "seed_degree_certifies_empty": int(sum(part[:, 2])),
            "full_answers_certified_from_prefix": {l: int(sum((part[:, 3] > 0) & (part[:, 3] <= l)))
                                                    for l in PREFIXES}}
    (HERE / "catalog-control.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
