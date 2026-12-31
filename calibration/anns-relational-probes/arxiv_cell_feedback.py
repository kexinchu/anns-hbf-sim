"""Does the identity of paid posting hits change subsequent IVF probes?"""
import json

import faiss
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from arxiv_citations import CUTOFFS, HERE, K, NQUERIES, ROOT, SEED, load


CELLS = 128
BUDGETS = (1, 4, 8, 16)


def matrices(edges, train, labels, n):
    local = np.full(n, -1, dtype=np.int32)
    local[train] = np.arange(len(train))
    rows = local[edges[:, 0]]
    keep = rows >= 0
    refs = edges[keep, 1]
    incidence = csr_matrix((np.ones(len(refs), dtype=np.int32), (rows[keep], refs)),
                           shape=(len(train), n))
    incidence.data.fill(1)
    row_for_cell = csr_matrix((np.ones(len(train), dtype=np.int32),
                               (labels, np.arange(len(train)))), shape=(CELLS, len(train)))
    directory = (row_for_cell @ incidence).T.tocsr()
    return incidence, incidence.tocsc(), directory


def probe(cells, order, labels, touched, eligible, truth, budget, sizes, known_by_cell):
    selected = order[cells[order]][:budget]
    exposed = np.isin(labels, selected)
    hits = int(np.sum(touched[truth] | exposed[truth]))
    work = int(np.sum(sizes[selected] - known_by_cell[selected]))
    scores = int(np.sum(exposed & ~touched & eligible))
    return selected, hits, work, scores


def main():
    edges, features, _, train, test = load(ROOT / "build/anns-relational-probes/arxiv.zip")
    sample = np.random.default_rng(SEED).choice(test, size=NQUERIES, replace=False)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    train_vectors = np.ascontiguousarray(features[train], dtype=np.float32)
    faiss.omp_set_num_threads(1)
    km = faiss.Kmeans(features.shape[1], CELLS, spherical=True, seed=4721, niter=12, nredo=1)
    km.train(train_vectors)
    labels = km.index.search(train_vectors, 1)[1][:, 0]
    sizes = np.bincount(labels, minlength=CELLS)
    forward, reverse, directory = matrices(edges, train, labels, len(features))
    prior = json.loads((HERE / "arxiv-citations.json").read_text())
    trials = [dict(zip(prior["per_trial_columns"], row)) for row in prior["per_trial"]]
    gold = {(row["query"], row["m"]): row["top_ids"] for row in trials}
    # Only a small public directory is an input to the two routing policies.
    # Exact bulk eligibility below is isolated for scoring/auditing their choices.
    qrefs = {int(q): set() for q in sample}
    for source, ref in edges[np.isin(edges[:, 0], sample)]:
        qrefs[int(source)].add(int(ref))
    all_stats = {}
    for q in sample:
        refs = np.asarray(sorted(qrefs[int(q)]), dtype=np.int32)
        lengths = np.diff(reverse.indptr)[refs]
        order = np.lexsort((refs, lengths))
        refs = refs[order[lengths[order] > 0]]
        pilot = (len(refs) + 1) // 2
        purchased, unpaid = refs[:pilot], refs[pilot:]
        posting_ids = [reverse.indices[reverse.indptr[r]:reverse.indptr[r + 1]] for r in purchased]
        ids = np.unique(np.concatenate(posting_ids)) if posting_ids else np.empty(0, dtype=np.int32)
        touched = np.zeros(len(train), dtype=bool)
        touched[ids] = True
        verified = forward[ids]  # full forward memberships read for ordinary verification
        known_by_cell = np.bincount(labels[ids], minlength=CELLS)
        residual = directory[unpaid].toarray()
        structural_nonempty = np.count_nonzero(residual, axis=0)
        charged = verified[:, unpaid].tocoo()
        np.add.at(residual, (charged.col, labels[ids[charged.row]]), -1)
        assert np.all(residual >= 0)
        observed_nonempty = np.count_nonzero(residual, axis=0)
        assert np.all(observed_nonempty <= structural_nonempty)
        known_counts = np.asarray(verified[:, refs].sum(axis=1)).ravel()
        # Full memberships and true rank are used exclusively to audit selected lists.
        full_counts = np.asarray(forward[:, refs].sum(axis=1)).ravel()
        assert np.array_equal(known_counts, full_counts[ids])
        enough = np.asarray([len(refs) >= m for m in CUTOFFS])
        cell_order = np.argsort(-(km.centroids @ features[q]), kind="stable")
        for active, m in zip(enough, CUTOFFS):
            valid = full_counts >= m
            legal = np.flatnonzero(valid)
            dots = np.einsum("ij,j->i", features[train[legal]], features[q], optimize=False)
            truth = legal[np.lexsort((train[legal], -dots))[:K]]
            assert np.array_equal(train[truth], gold[int(q),m])
            structural = structural_nonempty >= m
            observed = observed_nonempty >= m
            assert np.all(observed[labels[legal[~touched[legal]]]])
            for budget in BUDGETS:
                before, before_hits, before_rows, before_scores = probe(
                    structural, cell_order, labels, touched, valid, truth, budget, sizes, known_by_cell)
                after, after_hits, after_rows, after_scores = probe(
                    observed, cell_order, labels, touched, valid, truth, budget, sizes, known_by_cell)
                assert after_hits >= before_hits
                entry = all_stats.setdefault((m, budget), {})
                for name, value in {
                    "cases": 1, "cases_with_truth": len(truth) > 0,
                    "truth_items": len(truth), "direct_truth_hits": touched[truth].sum(),
                    "pilot_posting_ids": sum(map(len, posting_ids)) if active else 0,
                    "pilot_verified_docs": len(ids) if active else 0,
                    "pilot_forward_entries": verified.nnz if active else 0,
                    "incremental_directory_decrements": charged.nnz if active else 0,
                    "structural_hits": before_hits, "observed_hits": after_hits,
                    "route_changed": not np.array_equal(before, after), "hit_count_improved": after_hits > before_hits,
                    "structural_cells": len(before), "observed_cells": len(after),
                    "structural_candidate_rows": before_rows, "observed_candidate_rows": after_rows,
                    "structural_extra_exact_scores": before_scores, "observed_extra_exact_scores": after_scores,
                }.items():
                    entry[name] = entry.get(name, 0) + int(value)
    print("Writing arxiv-cell-feedback.json")
    report = {
        "reference": "Same official OGB data and 256 uniformly sampled test queries as arxiv-citations.json; all 768 ordered full or short gold results matched that study's independent forward-edge enumeration.",
        "geometry": {"faiss_version": faiss.__version__, "spherical_kmeans_clusters": CELLS,
                     "seed": 4721, "niter": 12, "training_rows": len(train),
                     "directory_nonzeros": directory.nnz,
                     "directory_csr_bytes": directory.data.nbytes + directory.indices.nbytes + directory.indptr.nbytes},
        "pilot": "If fewer than m nonempty training posting lists exist, stop immediately. Otherwise read the cheapest half (rounded up) of all nonempty query reference postings, breaking equal lengths by reference ID. Point-verify every touched document using its full forward citations, and credit all its direct hits and exact scores to both arms.",
        "structural": "Unseen docs can only receive matches from unpaid references. From the prebuilt (reference, IVF cell) count directory discard cells containing fewer than m distinct unpaid references. Open up to B surviving cells in centroid order; verify unresolved rows and score legal items in those cells.",
        "observed": "Same initial work, direct hits and centroid order. Subtract the paid, individually verified documents' occurrences on every unpaid reference in their cells. A cell now containing fewer than m distinct unpaid references can also be skipped. All retrieval decisions use available observations, without truth. No change to the reference purchasing order.",
        "accounting": "Summed over all queries including empty and short answers. Recall numerator counts all true filtered top-10 items exposed by the direct entries or selected cells; denominator sum min(k,legal). Equal maximum cell count, variable cell sizes and remaining rows; no cost equivalence or latency claim. Omitted directory lookup/sort overhead and relational cost of verifying remaining rows. IDs and rows refer only to the training collection.",
        "by_threshold": {m: {b: all_stats[(m, b)] for b in BUDGETS} for m in CUTOFFS},
    }
    (HERE / "arxiv-cell-feedback.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
