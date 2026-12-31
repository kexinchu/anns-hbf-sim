"""Oracle depth for ruling out unseen SciFact documents under a sum of token-frontier bounds."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISION = "56439c5e5429f6ac5357786db850a257ef4a771f"
REPO = "https://huggingface.co/datasets/robro612/scifact_answerai_colbert_small"
FILES = ["documents.npy", "doclens.npy", "queries.npy", "query_lens.npy", "queries_ids.npy", "gt_top100.tsv"]
K, SEED, COUNT = 10, 20261212, 32


def load_data(cache):
    cache.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name in FILES:
        path = cache/name
        if not path.exists():
            temp = path.with_suffix(path.suffix + ".part")
            urlretrieve(f"{REPO}/resolve/{REVISION}/{name}", temp)
            temp.replace(path)
        with path.open("rb") as source:
            hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
    arrays = {name[:-4]:np.load(cache/name, mmap_mode="r") for name in FILES if name.endswith(".npy")}
    return arrays, np.loadtxt(cache/"gt_top100.tsv"), hashes


def query_data(documents, query, offsets):
    # Keep the same stored precisions as the release. The reference score is
    # the sum of the maximum float32 dot products for each query token.
    scores = query @ documents.T
    docmax = np.maximum.reduceat(scores, offsets, axis=1)
    keep = 512
    top_ids = np.empty((len(query), keep), dtype=np.int32)
    for i, row in enumerate(scores):
        threshold = np.partition(row, len(row)-keep)[-keep]
        ids = np.flatnonzero(row >= threshold)
        top_ids[i] = ids[np.lexsort((ids, -row[ids]))[:keep]]
    scores.sort(axis=1)
    n = len(documents)
    first_lo = np.empty(docmax.shape, dtype=np.int32)
    first_hi = np.empty_like(first_lo)
    for i, row in enumerate(scores):
        # Every score above the best token has to appear before this document.
        # The tied score group provides rigorous bounds under any stable order.
        first_lo[i] = n - np.searchsorted(row, docmax[i], side="right") + 1
        first_hi[i] = n - np.searchsorted(row, docmax[i], side="left")
    unseen_bound = np.empty(n+1, dtype=np.float64)
    unseen_bound[:-1] = scores[:, ::-1].sum(axis=0, dtype=np.float64)
    unseen_bound[-1] = -np.inf
    grid = np.asarray([1 << i for i in range(4, n.bit_length()) if 1 << i < n] + [n])
    frontier = np.full((len(query), len(grid)), -np.inf, dtype=np.float32)
    frontier[:, :-1] = scores[:, n - grid[:-1] - 1]
    assert np.allclose(frontier.sum(axis=0, dtype=np.float64), unseen_bound[grid])
    return dict(docmax=docmax, first_lo=first_lo, first_hi=first_hi, unseen_bound=unseen_bound,
                grid=grid, frontier=frontier, top_token_ids=top_ids)


def describe(row, qidx, query_id, truth, n):
    docmax = row["docmax"]
    sums = docmax.sum(axis=0, dtype=np.float64)
    rank = np.lexsort((np.arange(len(sums)), -sums))
    reported = truth[(truth[:,0] == qidx) & (truth[:,2] <= K)]
    assert np.array_equal(rank[:K], reported[:,1].astype(np.int32)), (qidx, rank[:K], reported)
    assert np.allclose(sums[rank[:K]], reported[:,3], rtol=0, atol=2e-5)
    tau = sums[rank[K-1]]
    upper = row["unseen_bound"]
    # The next score after r token entries (one list per query token)
    # bounds every undiscovered document. Strict inequality handles top-k ties.
    r = int(np.flatnonzero(upper < tau)[0])
    assert r == 0 or upper[r-1] >= tau
    first_lo = row["first_lo"].min(axis=0)
    first_hi = row["first_hi"].min(axis=0)
    assert np.all(first_lo <= first_hi)
    top = rank[:K]
    assert np.max(first_lo[top]) <= r
    return dict(query_index=qidx, query_id=str(query_id), top10_docidx=top.tolist(), exact_10th=tau,
                prefix_per_stream=r, prefix_fraction=r/n, all_stream_entries=r*len(docmax),
                discovered_docs_at_bound_lo=int(np.sum(first_hi <= r)),
                discovered_docs_at_bound_hi=int(np.sum(first_lo <= r)),
                all_winners_first_discovered_lo=int(first_lo[top].max()),
                all_winners_first_discovered_hi=int(first_hi[top].max()),
                all_winners_visible_at_1000=int(np.sum(first_hi[top] <= 1000)),
                bound_at_1000=float(upper[1000]))


def summary(a):
    return dict(min=float(np.min(a)), median=float(np.median(a)), mean=float(np.mean(a)),
                p90=float(np.quantile(a, .90)), max=float(np.max(a)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT/"build/anns-maxsim-discovery")
    ap.add_argument("--out", type=Path, default=HERE/"scifact-oracle.json")
    args = ap.parse_args()
    arrays, truth, hashes = load_data(args.cache)
    docs = arrays["documents"].astype(np.float32)
    docs_shape = (1221388, 96)
    lengths = arrays["doclens"]
    assert docs.shape == docs_shape and len(lengths) == 5183 and lengths.sum() == len(docs)
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    queries = arrays["queries"]
    assert queries.shape == (300, 32, 96)
    selected = np.random.default_rng(SEED).choice(len(queries), size=COUNT, replace=False)
    trials = []
    for idx in selected:
        qidx = int(idx)
        cache_path = args.cache/f"query-{qidx:03d}.npz"
        qlen = arrays["query_lens"][qidx]
        extended = False
        if cache_path.exists():
            with np.load(cache_path) as existing:
                extended = "top_token_ids" in existing.files
        if not extended:
            parts = query_data(docs, queries[qidx, :qlen], offsets)
            # Readers can consume completed arrays as the run progresses.
            temp = cache_path.with_suffix(".part.npz")
            np.savez(temp, **parts)
            temp.replace(cache_path)
        with np.load(cache_path) as parts:
            result = describe(parts, qidx, arrays["queries_ids"][qidx], truth, len(docs))
        print(qidx, result["prefix_per_stream"], result["discovered_docs_at_bound_lo"], flush=True)
        trials.append(result)
    fields = ("prefix_per_stream", "prefix_fraction", "all_stream_entries", "discovered_docs_at_bound_lo",
              "discovered_docs_at_bound_hi", "all_winners_first_discovered_lo", "all_winners_first_discovered_hi",
              "all_winners_visible_at_1000")
    report = dict(source=f"{REPO}/tree/{REVISION}", file_sha256=hashes,
                  model="lightonai/answerai-colbert-small-v1@e507cd12947a2b4b52201d150967df3c19a90590",
                  dataset="Full BEIR SciFact test document collection; a third-party export of the model's token embeddings.",
                  documents=len(lengths), document_tokens=len(docs), dimensions=docs.shape[1],
                  sampled_queries=COUNT, sample_seed=SEED, sample_population=len(queries),
                  query_tokens="All model-emitted vectors including query mask expansions; 32 per query.",
                  method="Ideal streams sorted by exact token-token similarities. All streams advance equally by r raw tokens. Give the true 10th document score for free. Stop bounding fully undiscovered documents when the sum of the next raw scores is strictly below that threshold. No unseen bound for seen but incompletely scored documents is claimed. Constructing the ideal orders, threshold and scoring checks used exhaustive computation.",
                  interpretation="Depth is per raw token stream, not number of centroids, HNSW operations, FLOPs, or latency. Discovered-doc bounds bracket all possible tie orders of equal-valued tokens.",
                  top10_verified_against_published_ground_truth=COUNT, summary={f:summary([r[f] for r in trials]) for f in fields},
                  trials=trials)
    args.out.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
