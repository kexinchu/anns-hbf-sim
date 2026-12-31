"""A two-by-two ablation of a priced geometry -> citation -> geometry decision."""
import json

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from arxiv_cell_feedback import CELLS, matrices
from arxiv_citations import CUTOFFS, HERE, K, NQUERIES, ROOT, SEED, load


def rank(ids, vectors, query):
    scores = np.einsum("ij,j->i", vectors[ids], query, optimize=False)
    order = np.lexsort((ids, -scores))
    return ids[order], scores[order]


def pick(scores, refs, allowed):
    options = np.flatnonzero(allowed)
    if not len(options):
        return None
    return int(options[np.lexsort((refs[options], -scores[options]))[0]])


def run_one(refs, q, x, centers, radii, labels, sizes, forward, reverse, directory, m, expected):
    lengths = np.diff(reverse.indptr)[refs]
    refs = refs[lengths > 0]
    lengths = lengths[lengths > 0]
    if len(refs) < m:
        assert not len(expected)
        return {(g, r): (None, (), set(), {}) for g in (0, 1) for r in (0, 1)}
    hist = directory[refs].toarray()
    center_score = centers @ q
    order = np.argsort(-center_score, kind="stable")
    viable = np.count_nonzero(hist, axis=0) >= m
    order = order[viable[order]]
    first = order[:2]
    possible = np.flatnonzero(np.isin(labels, first))
    pilot = rank(possible, x, q)[0][:32]
    pilot_rows = forward[pilot]
    matches = pilot_rows[:, refs]
    pilot_count = np.asarray(matches.sum(axis=1)).ravel()
    pilot_legal = pilot[pilot_count >= m]
    pilot_by_cell = np.bincount(labels[pilot], minlength=CELLS)
    residual = hist.copy()
    entries = matches.tocoo()
    np.add.at(residual, (entries.col, labels[pilot[entries.row]]), -1)
    assert np.all(residual >= 0)
    window = order[:8]
    weights = 1 / (1 + np.arange(len(window)))
    # Each plan can deduct known rows using the shared residual directory.
    # The geometric feedback arm additionally uses whether the reference occurs
    # unusually often among the 32 nearest rows in the first two cells.
    static_utility = (residual[:, window] @ weights) / (lengths + 16)
    expected_pilot = hist @ (pilot_by_cell / sizes)
    actual_pilot = np.asarray(matches.sum(axis=0)).ravel()
    lift = (1 + actual_pilot) / (1 + expected_pilot)
    baseline = pick(static_utility, refs, lengths <= 128)
    choice = None if baseline is None else pick(static_utility * lift, refs, lengths <= lengths[baseline])
    # Truth is consulted only to score exposures and validate returned items.
    full_count = np.asarray(forward[:, refs].sum(axis=1)).ravel()
    full_legal = np.flatnonzero(full_count >= m)
    truth = rank(full_legal, x, q)[0][:K]
    assert np.array_equal(truth, expected)
    runs = {}
    for g, j in enumerate((baseline, choice)):
        already = np.zeros(len(x), dtype=bool)
        already[pilot] = True
        rem = residual.copy()
        ids_read = 0
        if j is None:
            fresh = np.empty(0, dtype=np.int32)
        else:
            ref = refs[j]
            posting = reverse.indices[reverse.indptr[ref]:reverse.indptr[ref+1]]
            ids_read = len(posting)
            fresh = posting[~already[posting]]
            rem[j] = 0
        checked = forward[fresh]
        certificate = checked[:, refs].tocoo()
        fresh_count = np.bincount(certificate.row, minlength=len(fresh))
        fresh_legal = fresh[fresh_count >= m]
        direct_legal = np.r_[pilot_legal, fresh_legal]
        assert np.array_equal(np.sort(direct_legal), np.sort(np.r_[pilot,fresh][full_count[np.r_[pilot,fresh]] >= m]))
        already[fresh] = True
        known = np.bincount(labels[np.r_[pilot, fresh]], minlength=CELLS)
        kth = -np.inf
        if len(direct_legal) >= K:
            kth = rank(direct_legal, x, q)[1][K-1]
        cap_mask = center_score + radii + 1e-10 >= kth
        structural = np.count_nonzero(rem, axis=0) >= m
        subtract = certificate.col != j if j is not None else np.ones(len(certificate.col), dtype=bool)
        np.add.at(rem, (certificate.col[subtract], labels[fresh[certificate.row[subtract]]]), -1)
        assert np.all(rem >= 0)
        observed = np.count_nonzero(rem, axis=0) >= m
        for r, feasible in enumerate((structural, observed)):
            selected = order[(feasible & cap_mask & (known < sizes))[order]][:8]
            extra = np.flatnonzero(~already & np.isin(labels, selected))
            legal_extra = extra[full_count[extra] >= m]
            exposed = np.r_[direct_legal, legal_extra]
            answer = rank(exposed, x, q)[0][:K]
            hits = set(answer) & set(truth)
            work = dict(geometry_pilot_scores=len(possible), pilot_forward_visits=pilot_rows.nnz,
                        posting_ids=ids_read, verify_fresh_forward_visits=checked.nnz,
                        fresh_legal_scores=len(fresh_legal), directory_decrements=certificate.col[subtract].size if r else 0,
                        cells=len(selected), final_rows=len(extra), final_forward_visits=np.diff(forward.indptr)[extra].sum(),
                        final_legal_scores=len(legal_extra), direct_truth_hits=np.isin(truth,direct_legal).sum())
            runs[g,r] = (int(refs[j]) if j is not None else None, tuple(selected), hits, work)
    return runs


def main():
    edges, vectors, _, train, test = load(ROOT / "build/anns-relational-probes/arxiv.zip")
    sample = np.random.default_rng(SEED).choice(test, size=NQUERIES, replace=False)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    x = vectors[train]
    faiss.omp_set_num_threads(1)
    km = faiss.Kmeans(x.shape[1], CELLS, spherical=True, seed=4721, niter=12, nredo=1)
    xf = np.ascontiguousarray(x, dtype=np.float32)
    km.train(xf)
    labels = km.index.search(xf, 1)[1][:, 0]
    centers = km.centroids.astype(np.float64)
    radii = np.zeros(CELLS)
    np.maximum.at(radii, labels, np.linalg.norm(x - centers[labels], axis=1))
    sizes = np.bincount(labels, minlength=CELLS)
    forward, reverse, directory = matrices(edges, train, labels, len(vectors))
    data = json.loads((HERE / "arxiv-citations.json").read_text())
    trials = [dict(zip(data["per_trial_columns"], row)) for row in data["per_trial"]]
    truth = {(row["query"], row["m"]): np.searchsorted(train, row["top_ids"]) for row in trials}
    qrefs = {int(q): set() for q in sample}
    for src, ref in edges[np.isin(edges[:, 0], sample)]:
        qrefs[int(src)].add(int(ref))
    groups = {}
    for m in CUTOFFS:
        totals = {str(g)+str(r): {} for g in (0,1) for r in (0,1)}
        counts = dict(queries=0, truth_items=0, reference_changed=0, geometry_changed_with_g=0,
                      geometry_changed_without_g=0, both_vs_neither_improved=0, both_vs_neither_worse=0)
        for q in sample:
            expected = truth[q,m]
            runs = run_one(np.asarray(sorted(qrefs[int(q)]), dtype=np.int32), vectors[q], x, centers, radii,
                           labels, sizes, forward, reverse, directory, m, expected)
            counts["queries"] += 1
            counts["truth_items"] += len(expected)
            counts["reference_changed"] += runs[0,0][0] != runs[1,0][0]
            counts["geometry_changed_with_g"] += runs[1,1][1] != runs[1,0][1]
            counts["geometry_changed_without_g"] += runs[0,1][1] != runs[0,0][1]
            delta = len(runs[1,1][2]) - len(runs[0,0][2])
            counts["both_vs_neither_improved"] += delta > 0
            counts["both_vs_neither_worse"] += delta < 0
            for (g,r), (_, _, hits, work) in runs.items():
                section = totals[str(g)+str(r)]
                for key, value in {**work, "hits": len(hits)}.items():
                    section[key] = section.get(key, 0) + int(value)
        counts["hit_count_interaction"] = totals["11"]["hits"] - totals["10"]["hits"] - totals["01"]["hits"] + totals["00"]["hits"]
        groups[m] = dict(comparison=counts, arms=totals)
    report = dict(data="Same official OGB snapshot and frozen 256 held-out query IDs as arxiv-citations.json. All truths cross-checked against its forward-edge gold.",
        geometry="128 spherical training-only Faiss cells. Seed 4721, 12 Lloyd iterations, faiss "+faiss.__version__,
        shared="Eliminate cells with fewer than m different query reference lists; look within first two feasible centroid cells, rank their vectors exactly, and point-verify the 32 closest. Credit the full results and subtract seen IDs from reference/cell counts in all arms. Choose up to one posting of length <=128. Verify all newly found docs and score valid docs directly; then open at most 8 feasible cells by centroid order. Every arm can use the exact current kth and certified per-cell centroid+radius bound. Structural skip excludes exhausted references, fully exhausted cells and already verified rows; the 2 initial cells remain available for their unverified rows.",
        G="Geometry -> relation policy. Default picks largest sum of remaining per-cell posting counts over first 8 feasible cells weighted 1/(1+centroid rank), divided by raw posting length+16. G multiplies this by (1+observed)/(1+expected) hits for this reference among the first 32 points, with expectation from the public per-cell incidence histograms and sample size in each cell. Constrain the chosen listing to be no longer than the default choice. Ties favor smaller reference ID.",
        R="Relation -> geometry policy. All arms check existence of at least m unpaid reference lists per unexplored cell. R subtracts additional known identities found by the purchased posting from the remaining reference/cell histograms. Only if the residual cell could still yield an eligible document can it take a final probe slot.",
        units="A single priced round, fixed exploratory parameters, no learned coefficients. Keys are two digits G then R. Hits count filtered gold items, including short answers. Report logical work for forward membership lists, reverse posting IDs, full geometry-pilot scores and eligible scores, charged separately. Sorting, metadata, heap and cache effects are untimed. Bulk matrix operations audit eligibility; the work ledger models forward verification of unresolved rows. Interactions are differences of hit counts, not latency or significance estimates.",
        by_threshold=groups)
    (HERE / "arxiv-feedback-loop.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
