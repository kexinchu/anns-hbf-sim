"""Exact cosine retrieval under a minimum shared-reference predicate on ogbn-arxiv."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
SHA = "49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276"
NQUERIES, SEED, K = 256, 20261212, 10
CUTOFFS = (1, 2, 4)
GATES = (10, 100, 1000)


def load(path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".zip.part")
        urlretrieve(URL, temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != SHA:
            raise ValueError("OGB archive checksum mismatch")
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("OGB archive checksum mismatch")
    with ZipFile(path) as archive:
        def read(member, dtype):
            with archive.open("arxiv/" + member + ".csv.gz") as compressed:
                with gzip.GzipFile(fileobj=compressed) as csvfile:
                    return np.loadtxt(csvfile, delimiter=",", dtype=dtype)
        return (read("raw/edge", np.int32), read("raw/node-feat", np.float64),
                read("raw/node_year", np.int32), np.sort(read("split/time/train", np.int32)),
                np.sort(read("split/time/test", np.int32)))


def stats(values):
    if not values:
        return None
    x = np.asarray(values)
    return dict(n=len(x), total=int(x.sum()), mean=round(float(x.mean()), 3),
                median=float(np.median(x)), p90=float(np.quantile(x, .90)),
                p99=float(np.quantile(x, .99)), max=int(x.max()))


def ranking(vectors, query, candidates, train):
    # Use a fixed float64 reduction and identical ties for subset/full scoring.
    values = np.einsum("ij,j->i", vectors[candidates], query, optimize=False)
    return candidates[np.lexsort((train[candidates], -values))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT/"build/anns-relational-probes")
    ap.add_argument("--out", type=Path, default=HERE/"arxiv-citations.json")
    args = ap.parse_args()
    edges, features, years, train, test = load(args.cache/"arxiv.zip")
    n, dims = features.shape
    assert (n, dims, len(edges)) == (169343, 128, 1166243)
    assert np.all(years[train] <= 2017) and np.all(years[test] >= 2019)
    queries = np.random.default_rng(SEED).choice(test, size=NQUERIES, replace=False)
    norms = np.linalg.norm(features, axis=1)
    assert np.all(np.isfinite(norms)) and np.all(norms > 0)
    features /= norms[:, None]
    x = features[train]
    local_id = np.full(n, -1, dtype=np.int32)
    local_id[train] = np.arange(len(train), dtype=np.int32)
    qrefs = {int(q): set() for q in queries}
    postings = {}
    # No undirected expansion. Each directed edge means source cites target.
    for source, target in edges.tolist():
        if source in qrefs:
            qrefs[source].add(target)
        local = int(local_id[source])
        if local >= 0:
            postings.setdefault(target, set()).add(local)
    lists = {ref: sorted(ids) for ref, ids in postings.items()}
    del postings
    # Independent forward truth. Dedup keys here without using the inverted
    # lists, scan every training edge for every query and aggregate by source.
    training_edges = edges[local_id[edges[:, 0]] >= 0]
    unique = np.unique(training_edges[:, 0].astype(np.int64)*n + training_edges[:, 1])
    source_ids, targets = np.divmod(unique, n)
    owners = local_id[source_ids]
    future = years[targets] > 2017
    all_candidates = np.arange(len(train))
    mark = np.zeros(n, dtype=bool)
    rows = []
    by_m = {m: [] for m in CUTOFFS}
    for query_id in queries:
        q = int(query_id)
        refs = qrefs[q]
        mark.fill(False)
        mark[list(refs)] = True
        mask = mark[targets]
        truth_counts = np.bincount(owners[mask], minlength=len(train))
        asof_counts = np.bincount(owners[mask & ~future], minlength=len(train))
        # This exhaustive geometric ordering is only an oracle reference.
        geo = ranking(x, features[q], all_candidates, train)
        pos = np.empty(len(train), dtype=np.int32)
        pos[geo] = np.arange(1, len(train)+1)
        nonempty = [lists[r] for r in sorted(refs) if r in lists]
        posting_len = sum(map(len, nonempty))
        for m in CUTOFFS:
            # Each row models an independent query. No cross-threshold reuse.
            # Directory lengths give a free impossibility check after |S| lookups.
            counts = Counter()
            reads = 0
            if len(nonempty) >= m:
                for posting in nonempty:
                    counts.update(posting)
                    reads += len(posting)
            eligible = np.fromiter((i for i, c in counts.items() if c >= m), dtype=np.int32)
            truth = np.flatnonzero(truth_counts >= m)
            assert np.array_equal(np.sort(eligible), truth)
            answer = ranking(x, features[q], eligible, train)[:K]
            expected = geo[truth_counts[geo] >= m][:K]
            assert np.array_equal(answer, expected)
            # Full top-10 depth is undefined if there are <10 answers.
            depth = int(pos[expected[-1]]) if len(expected) == K else None
            hits = [int(np.count_nonzero(pos[expected] <= gate)) for gate in GATES]
            alternate_top = geo[asof_counts[geo] >= m][:K]
            values = dict(query=q, m=m, references=len(refs), nonempty_lists=len(nonempty),
                          posting_entries_before_gate=posting_len, posting_entries=reads,
                          touched_docs=len(counts), eligible_scored=len(eligible),
                          short_skip=int(len(nonempty) < m), depth_to_10th=depth,
                          hits_at_10=hits[0], hits_at_100=hits[1], hits_at_1000=hits[2],
                          changed_if_training_refs_cut_at_2017=int(not np.array_equal(alternate_top, expected)),
                          top_ids=[int(v) for v in train[answer]])
            rows.append(values)
            by_m[m].append(values)
    summaries = {}
    for m, group in by_m.items():
        get = lambda z: [r[z] for r in group]
        total_returned = sum(min(K, v) for v in get("eligible_scored"))
        full = [r for r in group if r["depth_to_10th"] is not None]
        summaries[m] = dict(
            empty=sum(x == 0 for x in get("eligible_scored")),
            short_nonempty=sum(0 < x < K for x in get("eligible_scored")), full=len(full),
            metadata_proves_empty=sum(get("short_skip")),
            directory_lookups=stats(get("references")), posting_entries_scanned=stats(get("posting_entries")),
            distinct_documents_counted=stats(get("touched_docs")), cosine_scores=stats(get("eligible_scored")),
            full_10_posting_entries_scanned=stats([r["posting_entries"] for r in full]),
            full_10_cosine_scores=stats([r["eligible_scored"] for r in full]),
            fraction_of_exhaustive_cosine_scores=sum(get("eligible_scored"))/(len(train)*len(group)),
            possible_topk_items=total_returned,
            geometry_unfiltered_prefix={gate:dict(filtered_topk_items_hit=sum(get(f"hits_at_{gate}")),
                micro_recall=sum(get(f"hits_at_{gate}"))/total_returned if total_returned else None,
                full_10_queries_reached=sum(r["depth_to_10th"] <= gate for r in full))
                for gate in GATES},
            unfiltered_prefix_depth_to_all_10_conditional=stats([r["depth_to_10th"] for r in full]),
            queries_with_changed_topk_if_training_refs_cut_at_2017=sum(get("changed_if_training_refs_cut_at_2017")))
    output = dict(dataset="ogbn-arxiv", official="https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv",
                  url=URL, archive_sha256=SHA, nodes=n, features=dims, edges=len(edges),
                  train_documents=len(train), official_test_documents=len(test),
                  sample=dict(queries=NQUERIES, seed=SEED, numpy=np.__version__,
                              method="PCG64 uniform without replacement from sorted official test IDs, before inspecting edges or answers"),
                  relation="Distinct shared outgoing references to nodes represented in ogbn-arxiv. Uses as-recorded edges of training papers; reports sensitivity to dropping references published after 2017.",
                  embedding="Official 128-dimensional averaged title/abstract word features, float64 normalized cosine, ties by ascending original node ID.",
                  cost="Posting entries are integer document-ID reads (excluding directory lookups); distinct documents are Counter keys; one 128-D exact cosine per eligible training paper. Prefix depth is an exhaustive rank oracle, not ANN work or latency. No wall-clock/byte equivalence is assumed.",
                  truth="Full training forward-edge scan by source + exhaustive independent cosine order; eligible sets and ordered top-k checked for all 768 queries/thresholds.",
                  train_unique_citations=len(unique), train_citations_to_post2017=int(future.sum()),
                  sampled_reference_count=stats([len(qrefs[q]) for q in queries]), summaries=summaries,
                  per_trial_columns=list(rows[0]))
    # Keep the summaries readable while placing each reproducible trial on one line.
    body = json.dumps(output, indent=2)[:-2]
    records = ",\n".join("    " + json.dumps(list(row.values()), separators=(",", ":")) for row in rows)
    args.out.write_text(body + ',\n  "per_trial": [\n' + records + "\n  ]\n}\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
