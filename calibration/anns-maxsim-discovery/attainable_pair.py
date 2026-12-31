"""Can query-independent group-local cell envelopes and actual document occupancy prune MaxSim?"""
import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from group_bounds import pair_columns, partitions
from scifact_oracle import HERE, ROOT

NCELLS = 256
VERIFY = 32
EPS = 2e-5


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def candidate_threshold(q, centers, occupied, offsets, tokens):
    # Centroid-only MaxSim over all document cell IDs. Select using query-independent index data,
    # then compute exact raw-token scores for those 32 documents, breaking ties by corpus ID.
    cent_scores = q @ centers.T
    upper_proxy = np.array([cent_scores[:, cells].max(axis=1).sum(dtype=np.float64) for cells in occupied])
    selected = np.lexsort((np.arange(len(occupied)), -upper_proxy))[:VERIFY]
    scores = []
    for d in selected:
        tile = tokens[offsets[d]:offsets[d+1]].astype(np.float32)
        scores.append((q @ tile.T).max(axis=1).sum(dtype=np.float64))
    kth = np.sort(scores)[-10]
    return selected, scores, float(kth), int(np.diff(offsets)[selected].sum())


def cell_envelopes(tokens, starts):
    lens = np.diff(np.r_[starts, len(tokens)])
    x = tokens.astype(np.float64)
    sums = np.add.reduceat(x, starts, axis=0)
    centers = (sums/np.linalg.norm(sums, axis=1, keepdims=True)).astype(np.float32)
    center = np.repeat(centers.astype(np.float64), lens, axis=0)
    norm = np.linalg.norm(x, axis=1)
    assert np.all(norm > 0) and np.isfinite(center).all()
    radial = np.maximum.reduceat(np.linalg.norm(x-center, axis=1), starts)
    maxnorm = np.maximum.reduceat(norm, starts)
    cos = np.einsum("ij,ij->i", x, center) / (norm * np.linalg.norm(center, axis=1))
    mincos = np.minimum.reduceat(cos, starts)
    return centers, radial, maxnorm, mincos


def local_bounds(q, centers, radius, norm, mincos):
    q = q.astype(np.float64)
    c = centers.astype(np.float64)
    nq = np.linalg.norm(q, axis=1, keepdims=True)
    dot = q @ c.T
    ball = dot + nq*radius
    theta = np.arccos(np.clip(dot/(nq*np.linalg.norm(c, axis=1)), -1, 1))
    aperture = np.arccos(np.clip(mincos, -1, 1))
    cap = nq*norm*np.maximum(0, np.cos(np.maximum(0, theta-aperture)))
    return np.minimum(ball, cap) + EPS


def measured(caps, pairs):
    # caps[i,d] is the best per-cell cap over every cell actually occupied by d.
    # max_d(caps[i,d]+caps[j,d]) enumerates EXACTLY compatible cell pairs:
    # two cells are compatible iff at least one common document occupies both.
    singleton = caps.max(axis=1).sum()
    paired = sum(caps[p].sum(axis=0).max() for p in pairs)
    same_document = caps.sum(axis=0).max()
    assert singleton + 1e-9 >= paired >= same_document - 1e-9
    return [float(singleton), float(paired), float(same_document)]


def collect(results, family, caps, pairs, remaining, truth, legal, upper_tau):
    values = measured(caps[:, remaining], pairs)
    assert np.min(values) >= truth[remaining].max() - 1e-7
    for criterion, tau in (("verified_kth", legal), ("oracle_kth", upper_tau)):
        for level, val in zip(("independent", "same_doc_pairs", "same_doc_all"), values, strict=True):
            row = results.setdefault((family, criterion, level), dict(groups=0, docs=0, removed_groups=0,
                                                                        removed_docs=0, margins=[]))
            row["groups"] += 1
            n = int(np.count_nonzero(remaining))
            row["docs"] += n
            # Bound the reference fp32 score even when vector multiplication changes reduction order.
            margin = val - tau
            row["margins"].append(margin)
            if margin < -EPS*32:
                row["removed_groups"] += 1
                row["removed_docs"] += n


def main(args):
    cache = args.cache
    ref = json.loads((HERE/"scifact-oracle.json").read_text())
    cooccur = json.loads((HERE/"cell-cooccurrence.json").read_text())
    docs = np.load(cache/"documents.npy", mmap_mode="r")
    lens = np.load(cache/"doclens.npy")
    queries = np.load(cache/"queries.npy")
    qlens = np.load(cache/"query_lens.npy")
    offsets = np.r_[0, np.cumsum(lens)]
    groups = partitions(cache)["semantic_128"]
    assert digest(groups) == cooccur["group_labels_sha256"]
    with np.load(cache/"ivf-256-spherical-v1.npz") as index:
        cells, centers = index["ids"], index["centers"]
    assert digest(cells) == cooccur["counts"]["256"]["token_cell_ids_sha256"]
    owners = np.repeat(np.arange(len(lens)), lens)
    present = np.zeros((len(lens), NCELLS), dtype=bool)
    present[owners, cells] = True
    occupied = [np.flatnonzero(row) for row in present]
    nqueries = args.queries
    if not 1 <= nqueries <= len(ref["trials"]):
        raise ValueError("requested sample must be a prefix of the pinned 32-query sample")
    selected = [row["query_index"] for row in ref["trials"][:nqueries]]
    samples = []
    for qid in selected:
        q = queries[qid,:qlens[qid]]
        with np.load(cache/f"query-{qid:03d}.npz") as saved:
            dmax = saved["docmax"].astype(np.float64)
        truth = dmax.sum(axis=0)
        chosen, exact, legal, row_reads = candidate_threshold(q, centers, occupied, offsets, docs)
        assert np.max(np.abs(truth[chosen]-exact)) < 2e-5
        best = np.lexsort((np.arange(len(truth)), -truth))[:10]
        assert best.tolist() == ref["trials"][len(samples)]["top10_docidx"]
        samples.append(dict(q=q, qid=qid, dmax=dmax, truth=truth, chosen=chosen, legal=legal,
                            oracle=float(truth[best[-1]]), top10_selected=len(set(chosen)&set(best)),
                            candidate_token_rows=row_reads, pairs=pair_columns(q), results={}))
    # Sort once into contiguous group-cell segments, keeping original order inside each segment.
    key = groups[owners].astype(np.int64)*NCELLS + cells
    order = np.argsort(key, kind="stable")
    keys = key[order]
    group_offsets = np.searchsorted(keys, np.arange(129)*NCELLS)
    bitmap_bytes = nc = 0
    for g in range(128):
        ids = np.flatnonzero(groups == g)
        packed = np.packbits(present[ids].T, axis=1, bitorder="little")
        bitmap_bytes += packed.nbytes
        per_doc = np.unpackbits(packed, axis=1, bitorder="little")[:, :len(ids)].T.astype(bool)
        rows = order[group_offsets[g]:group_offsets[g+1]]
        used, starts = np.unique(cells[rows], return_index=True)
        assert np.array_equal(np.flatnonzero(per_doc.any(axis=0)), used)
        nc += len(used)
        raw = docs[rows].astype(np.float32)
        local = cell_envelopes(raw, starts)
        membership = [np.flatnonzero(row) for row in per_doc[:, used]]
        for sample in samples:
            q = sample["q"]
            safe = local_bounds(q, *local)
            exact_cell = np.maximum.reduceat(q @ raw.T, starts, axis=1).astype(np.float64)
            assert np.all(exact_cell <= safe)
            remaining = ~np.isin(ids, sample["chosen"])
            if not remaining.any():
                continue
            exact_doc = sample["dmax"][:, ids]
            for name, per_cell in (("stored_group_cell_envelope", safe), ("oracle_group_cell_maxima", exact_cell)):
                caps = np.stack([per_cell[:, cols].max(axis=1) for cols in membership], axis=1)
                if name.startswith("oracle"):
                    # Align exact diagnostic dot products across BLAS kernels.
                    caps += EPS
                assert np.all(caps >= exact_doc)
                # Independent bitmap audit of first disjoint pair without enumerating the common document.
                if g == 0 and sample is samples[0]:
                    i, j = sample["pairs"][0]
                    p = np.packbits(per_doc[remaining][:, used].T, axis=1)
                    compat = (p[:,None,:] & p[None,:,:]).any(axis=2)
                    best_pair = (per_cell[i,:,None] + per_cell[j,None,:])[compat].max()
                    trial = (caps[i]+caps[j])[remaining].max()
                    assert abs(trial-best_pair) < 3*EPS
                collect(sample["results"], name, caps, sample["pairs"], remaining, sample["truth"][ids],
                        sample["legal"], sample["oracle"])
            collect(sample["results"], "oracle_same_document_token_maxima", exact_doc, sample["pairs"], remaining,
                    sample["truth"][ids], sample["legal"], sample["oracle"])
    combined = {}
    queries_out = []
    for sample in samples:
        per_query = {}
        for key,r in sample["results"].items():
            aggregate = combined.setdefault(key, dict(groups=0, docs=0, removed_groups=0, removed_docs=0, margins=[]))
            for col in ("groups", "docs", "removed_groups", "removed_docs"):
                aggregate[col] += r[col]
            aggregate["margins"].extend(r["margins"])
            per_query["/".join(key)] = [r["removed_groups"], r["removed_docs"]]
        queries_out.append(dict(query_index=sample["qid"], verified_top32_ids=sample["chosen"].tolist(),
                                verified_kth=sample["legal"], oracle_kth=sample["oracle"],
                                recovered_oracle_top10=sample["top10_selected"],
                                candidate_raw_token_rows=sample["candidate_token_rows"],
                                pruned_groups_and_docs=per_query))
    totals = {}
    for (family, threshold, method),r in combined.items():
        margins = r.pop("margins")
        r["upper_minus_kth_min_median_max"] = [float(np.min(margins)),float(np.median(margins)),float(np.max(margins))]
        totals.setdefault(family,{}).setdefault(threshold,{})[method] = r
    result = dict(dataset=ref["source"], model=ref["model"], docs=len(lens), tokens=len(docs),
                  queries=nqueries, query_protocol="First N in scifact-oracle.json's frozen 32-query sample; all score components.",
                  pilot="Score every document by centroid-only MaxSim over its occupied global cells, exact-score top 32 from raw document rows, and take verified tenth. Exclude only those verified documents from each group's population. Oracle threshold uses true globally tenth.",
                  attainable="For each occupied group/cell precompute unit centroid from member token sum, maximum L2 residual, minimum directional cosine, maximum norm. Outward float64 cap combines spherical and residual balls with 2e-5 per-term margin. Group-cell membership is a precomputed packed bitmap. Evaluate all cell combinations realizable by the same document via factorization through document occupancy. No unverified document tokens needed at query time for this family.",
                  methods="independent sums group maxima separately per query position; same_doc_pairs enforces common ID for the two cells in each of 16 disjoint query-derived pairs; same_doc_all enforces the same ID for all 32 maxima, the tightest single-group bound from these occupied cell caps. All apply to entire unverified group. Count only bounds below kth by >32*2e-5.",
                  oracles="oracle_group_cell_maxima exhaustively evaluates actual tokens of the group/cell for the current query. oracle_same_document_token_maxima exhaustively evaluates components per document; its same_doc_all is the true best score remaining in each group. Neither is an online serving proposal.",
                  accounting=dict(semantic_groups=128, global_cells=NCELLS, nonempty_group_cell_buckets=nc,
                                  index_group_cell_cap_bytes=nc*(96*4+3*8), group_cell_packed_bitmap_bytes=bitmap_bytes,
                                  global_centroid_bytes=centers.nbytes, nonempty_document_cell_incidences=int(present.sum()),
                                  group_labels_sha256=digest(groups), token_cell_labels_sha256=digest(cells),
                                  candidate_count=VERIFY, exact_query_token_dots_per_candidate_row=32,
                                  scoring_note="Group-local cap data stores float32 centers and three float64 terms. Excludes directory, raw vectors, global IDs, and offsets. Implemented cap path evaluates every nonempty group/cell against every query position. Oracle validation and Python wall time excluded from modeled serving cost."),
                  totals=totals, trials=queries_out)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    for family,rows in totals.items():
        print(family,{name:{k:(v["removed_groups"],v["removed_docs"]) for k,v in rr.items()} for name,rr in rows.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"build/anns-maxsim-discovery")
    parser.add_argument("--queries",type=int,default=8)
    parser.add_argument("--out",type=Path,default=HERE/"attainable_pair.json")
    faiss.omp_set_num_threads(1)
    with threadpool_limits(limits=2):
        main(parser.parse_args())
