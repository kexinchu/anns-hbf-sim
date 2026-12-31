"""Measure whole-cell/whole-document read choices for a fixed centroid-selected refinement graph."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order

from scifact_oracle import HERE, ROOT

SIZES = (32, 128, 512, 1024)
CELLS = 256


def cover(mask, doc_rows, cell_rows):
    n, m = mask.shape
    source, sink = n+m, n+m+1
    ds, cs = np.nonzero(mask)
    inf = int(doc_rows.sum()+1)
    rows = np.r_[np.full(n, source), ds, np.arange(m)+n]
    cols = np.r_[np.arange(n), cs+n, np.full(m, sink)]
    capacity = coo_matrix((np.r_[doc_rows, np.full(len(ds), inf), cell_rows], (rows, cols)),
                          shape=(sink+1,sink+1), dtype=np.int64).tocsr()
    solution = maximum_flow(capacity, source, sink)
    residual = capacity - solution.flow
    residual.eliminate_zeros()
    assert np.all(residual.data > 0)
    reachable = set(breadth_first_order(residual, source, directed=True, return_predecessors=False))
    doc = np.array([i not in reachable for i in range(n)])
    cell = np.array([i+n in reachable for i in range(m)])
    assert np.all((doc[:,None] | cell)[mask])
    work = int(doc_rows[doc].sum()+cell_rows[cell].sum())
    assert work == solution.flow_value
    return work, doc, cell


def prefixes(mask, doc_rows, cell_rows):
    n, m = mask.shape
    degree = mask.sum(axis=0)
    active = np.flatnonzero(degree)
    # For any chosen prefix of lists, buy a document iff at least one requested cell remains.
    policies = {"cell_degree":degree, "cell_degree_per_row":degree/cell_rows,
                "document_rows_incident_per_cell_row":(doc_rows @ mask)/cell_rows}
    best = {}
    for name, weight in policies.items():
        order = active[np.lexsort((active, -weight[active]))]
        position = np.zeros(m, dtype=int)
        position[order] = np.arange(1,len(order)+1)
        last = (mask * position).max(axis=1)
        paid_docs = doc_rows.sum()-np.bincount(last, weights=doc_rows, minlength=len(order)+1).cumsum()
        cost = np.r_[0, np.cumsum(cell_rows[order])] + paid_docs
        depth = int(np.argmin(cost))
        best[name] = dict(rows=int(cost[depth]), prefix=depth, documents=int(np.sum(last>depth)),
                          cells=depth)
    # Alternatively verify a prefix of documents in original descending centroid proxy score order.
    last_doc = (mask*np.arange(1,n+1)[:,None]).max(axis=0)
    cell_cost = np.bincount(last_doc, weights=cell_rows, minlength=n+1)
    costs = np.r_[0, np.cumsum(doc_rows)] + cell_rows.sum()-cell_cost.cumsum()
    depth = int(np.argmin(costs))
    best["ranked_documents"] = dict(rows=int(costs[depth]), prefix=depth, documents=depth,
                                    cells=int(np.sum(last_doc>depth)))
    return best


def main(args):
    ref = json.loads((HERE/"scifact-oracle.json").read_text())
    index_ref = json.loads((HERE/"cell-cooccurrence.json").read_text())["counts"]["256"]
    with np.load(args.cache/"ivf-256-spherical-v1.npz") as z:
        token_cell, centers = z["ids"], z["centers"]
    cell_sha = hashlib.sha256(token_cell.tobytes()).hexdigest()
    centroid_sha = hashlib.sha256(centers.tobytes()).hexdigest()
    assert cell_sha == index_ref["token_cell_ids_sha256"] and centroid_sha == index_ref["centroids_sha256"]
    lens = np.load(args.cache/"doclens.npy")
    owners = np.repeat(np.arange(len(lens)), lens)
    counts = np.bincount(owners*CELLS+token_cell, minlength=len(lens)*CELLS).reshape(-1,CELLS)
    cell_rows = counts.sum(axis=0)
    assert np.array_equal(counts.sum(axis=1),lens) and np.array_equal(cell_rows, np.bincount(token_cell))
    occupied = [np.flatnonzero(d) for d in counts]
    queries = np.load(args.cache/"queries.npy")
    qlens = np.load(args.cache/"query_lens.npy")
    trials = []
    assert 1 <= args.queries <= len(ref["trials"])
    for sample in ref["trials"][:args.queries]:
        qid = sample["query_index"]
        q = queries[qid,:qlens[qid]]
        # Compute the proxy once using the publisher's q vectors and all model positions.
        dots = q @ centers.T
        mask = np.zeros_like(counts, dtype=bool)
        proxy = np.empty(len(lens), dtype=np.float64)
        for d,c in enumerate(occupied):
            winning = c[dots[:,c].argmax(axis=1)]  # c is ascending, so ties favor smaller cell ID.
            proxy[d] = dots[np.arange(len(q)),winning].sum(dtype=np.float64)
            mask[d,winning] = True
        shortlist = np.lexsort((np.arange(len(lens)), -proxy))
        for n in SIZES:
            idx = shortlist[:n]
            edges = mask[idx]
            lengths = lens[idx]
            work, doc, cell = cover(edges, lengths, cell_rows)
            fixed = prefixes(edges, lengths, cell_rows)
            prefix = min(row["rows"] for row in fixed.values())
            pure_doc = int(lengths.sum())
            pure_cell = int(cell_rows[edges.any(axis=0)].sum())
            gather = int(counts[idx][edges].sum())
            assert gather <= work <= prefix <= min(pure_doc,pure_cell)
            trials.append(dict(query_index=qid, shortlist=n, edges=int(edges.sum()), cells_touched=int(edges.any(axis=0).sum()),
                               pure_document_rows=pure_doc, pure_cell_rows=pure_cell, min_cover_rows=work,
                               optimum_chosen_documents=int(doc.sum()), optimum_chosen_cells=int(cell.sum()),
                               optimum_document_rows=int(lengths[doc].sum()), optimum_cell_rows=int(cell_rows[cell].sum()),
                               strict_gain_over_pure_rows=min(pure_doc,pure_cell)-work,
                               strongest_prefix_rows=prefix, extra_gain_over_prefix_rows=prefix-work,
                               gather_required_rows=gather, gather_contiguous_blocks=int(edges.sum()),
                               prefix_controls=fixed,
                               shortlist_sha256=hashlib.sha256(idx.astype("<i4").tobytes()).hexdigest()))
    summary = {}
    for n in SIZES:
        t = [row for row in trials if row["shortlist"] == n]
        def total(key):
            return sum(row[key] for row in t)
        pure = sum(min(row["pure_document_rows"],row["pure_cell_rows"]) for row in t)
        best, pref = total("min_cover_rows"), total("strongest_prefix_rows")
        summary[n] = dict(queries=len(t), strict_mixed_better_than_both_pure=sum(row["strict_gain_over_pure_rows"]>0 for row in t),
                          chosen_optimum_includes_both=sum(row["optimum_chosen_documents"]>0 and row["optimum_chosen_cells"]>0 for row in t),
                          strictly_better_than_best_prefix=sum(row["extra_gain_over_prefix_rows"]>0 for row in t),
                          pure_document_rows=total("pure_document_rows"), pure_cell_rows=total("pure_cell_rows"),
                          per_query_best_pure_rows=pure, strongest_prefix_rows=pref, min_cover_rows=best,
                          pooled_saved_vs_best_pure_fraction=(pure-best)/pure,
                          pooled_saved_vs_best_prefix_fraction=(pref-best)/pref,
                          ideal_addressable_gather_rows=total("gather_required_rows"),
                          pooled_gather_to_min_cover_fraction=total("gather_required_rows")/best,
                          mean_selected_cells=float(np.mean([r["optimum_chosen_cells"] for r in t])),
                          mean_selected_documents=float(np.mean([r["optimum_chosen_documents"] for r in t])))
    result = dict(dataset=ref["source"], model=ref["model"], sample="Prefix in the stored order of scifact-oracle.json's frozen random sample; intact 32 positions per query.",
                  documents=len(lens),tokens=int(lens.sum()),cells=CELLS,query_count=args.queries,
                  cell_assignment_sha256=cell_sha,centroids_sha256=centroid_sha,
                  graph="For every document use the max query-token/centroid dot over its occupied cells per query position; sum these values to rank all documents and retain its winning cell per position for each shortlisted document. Deduplicate (document,cell) edges; lower document/cell ID breaks ties.",
                  cost="Whole document cost = all its original token rows. Whole cell cost = all token rows in that cell across the entire corpus, including outside the shortlist. Costs add across actions even if one token would occur under both reads. One action covers all incident selected edges. Ignore routing, latency, random I/O, scoring not performed, and header costs. Counts are per query, then pooled. We keep this proxy evidence graph fixed: it does not certify exact MaxSim or top-k.",
                  optimum="Min cut of source->document (true doc length), doc->cell (infinite), cell->sink (true cell length). Audit the returned cover's cost, feasibility and equal max-flow value. Strict mixed advantage requires strictly beating both pure plans, independent of tie breaking.",
                  stronger_control="For each query choose the cheapest prefix among all lengths and four deterministic orders: descending cell degree, degree per row, sum of incident document lengths per cell row, and descending candidate score over documents. Complete uncovered edges using the opposite endpoint type. This control sees all candidate memberships and all induced costs, not exact token scores.",
                  gather="A perfect (document,cell) directory permits gathering precisely the requested token rows, read once for all component positions. Counts are rows, not observed I/O. Number of requested blocks is realizable as one block per pair when physically grouped by document and cell. Free seek and directory lookup make this an optimistic bound on payload rows for exact refinement of these edges.",
                  summary=summary,trials=trials)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    for n,r in summary.items():
        print(n,r,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/"build/anns-maxsim-discovery")
    p.add_argument("--out",type=Path,default=HERE/"cell_doc_cover.json")
    p.add_argument("--queries",type=int,default=16)
    main(p.parse_args())
