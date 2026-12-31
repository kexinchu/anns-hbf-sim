"""Measure the best possible document-group pruning when token maxima must co-occur."""
import json

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from scifact_oracle import HERE, ROOT


def partitions(cache):
    docs = np.load(cache / "documents.npy", mmap_mode="r")
    lens = np.load(cache / "doclens.npy")
    offsets = np.r_[0, np.cumsum(lens)]
    features = np.empty((len(lens), docs.shape[1]), dtype=np.float32)
    for lo in range(0, len(lens), 128):
        hi = min(lo + 128, len(lens))
        part = docs[offsets[lo]:offsets[hi]].astype(np.float32)
        features[lo:hi] = np.add.reduceat(part, offsets[lo:hi]-offsets[lo], axis=0)
    faiss.normalize_L2(features)
    groups = {"global": np.zeros(len(lens), dtype=np.int32)}
    for k in (32, 128):
        km = faiss.Kmeans(docs.shape[1], k, niter=15, seed=8187, spherical=True, min_points_per_centroid=1)
        km.train(features)
        labels = km.index.search(features, 1)[1][:,0]
        groups[f"semantic_{k}"] = labels
        groups[f"shuffled_{k}"] = np.random.default_rng(8187).permutation(labels)
    return groups


def pair_columns(query):
    # Select dissimilar query vectors using only their embeddings. Every
    # component occurs exactly once, so a sum of pair maxima remains an upper bound.
    q = query / np.linalg.norm(query, axis=1, keepdims=True)
    sim = q @ q.T
    remaining = list(range(len(q)))
    pairs = []
    while remaining:
        i = remaining.pop(0)
        if remaining:
            j = min(remaining, key=lambda col: (sim[i,col], col))
            remaining.remove(j)
            pairs.append([i,j])
        else:
            pairs.append([i])
    return pairs


def group_caps(group, live, contributions):
    group = group[live]
    caps = np.zeros((group.max()+1, contributions.shape[0]), dtype=np.float64)
    caps.fill(-np.inf)
    np.maximum.at(caps, group, contributions[:,live].T)
    return caps.sum(axis=1)[group]


def accumulate(totals, key, labels, active, singles, pairs, scores, gold, tau, population, winners):
    u1 = group_caps(labels, active, singles)
    u2 = group_caps(labels, active, pairs)
    assert np.all(u1 + 1e-10 >= u2) and np.all(u2 + 1e-10 >= scores[active])
    section = totals.setdefault(key, {"queries":0, population:0, winners:0,
                                      "singleton_pruned":0, "paired_pruned":0,
                                      "singleton_certifies_all":0, "paired_certifies_all":0})
    section["queries"] += 1
    section[population] += int(active.sum())
    section[winners] += int(active[gold].sum())
    for method, caps in [("singleton",u1), ("paired",u2)]:
        pruned = caps < tau - 1e-10
        section[method+"_pruned"] += int(pruned.sum())
        section[method+"_certifies_all"] += int(pruned.all())


def main():
    cache = ROOT / "build/anns-maxsim-discovery"
    oracle = json.loads((HERE / "scifact-oracle.json").read_text())
    queries = np.load(cache / "queries.npy")
    faiss.omp_set_num_threads(1)
    groups = partitions(cache)
    totals = {}
    seen_stats = {}
    for row in oracle["trials"]:
        q = row["query_index"]
        with np.load(cache / f"query-{q:03d}.npz") as data:
            s = data["docmax"].astype(np.float64)
            first = data["first_hi"].min(axis=0)
        scores = s.sum(axis=0)
        gold = row["top10_docidx"]
        assert np.array_equal(np.argsort(-scores,kind="stable")[:10], gold)
        tau = scores[gold[-1]]
        pcs = np.asarray([s[ids].sum(axis=0) for ids in pair_columns(queries[q,:len(s)])])
        for depth in (0, 32, 128, 512):
            live = first > depth
            for name, labels in groups.items():
                if np.any(live):
                    accumulate(totals, (depth,name), labels, live, s, pcs, scores, gold, tau,
                               "unseen", "missed_top10")
                if np.any(~live):
                    accumulate(seen_stats, (depth,name), labels, ~live, s, pcs, scores, gold, tau,
                               "seen", "discovered_top10")
    report = dict(source=oracle["source"], queries=len(oracle["trials"]),
        working_set="Same full SciFact database, all 32 sampled queries and exact model top-10 as scifact-oracle.json. At raw depth r per exactly sorted query-token stream drop only documents certain to have appeared under every score tie order.",
        groups="Group all documents by a spherical clustering of mean token embeddings, before seeing queries. Matched controls independently shuffle group memberships preserving every group size. Global uses one group.",
        bounds="First obtain the true final kth and all individual document/query-token maxima for free. For each group of still unseen documents, singleton bound sums the maximum for each query-token independently. Paired bound greedily pairs each successive query token with its least-cosine-similar unpaired partner, and takes the maximum same-document sum for each disjoint pair. Both dominate every true score in the group. The paired bound requires joint information. No summary that cheaply supplies either exact bound online is assumed.",
        units="Pooled counts of query-document pairs. Entire group pruned only under a strict upper bound below the true kth. This shows a limit for particular representations, not an implementable saving, achieved recall, or a clock-time claim.",
        seen_note="Additional study applies the identical group upper bounds exclusively to documents already certain to have appeared. It includes winners in the denominator and assumes no document has yet been fully verified.",
        seen_by_depth={d:{name:seen_stats[d,name] for name in groups} for d in (32,128,512)},
        by_depth={d:{name:totals[d,name] for name in groups} for d in (0,32,128,512)})
    (HERE / "group-bounds.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
