"""Test obtainable unseen-document certificates from a physical token IVF on SciFact."""
import argparse
import hashlib
import json
from pathlib import Path
import string
import unicodedata
from urllib.request import urlretrieve

import numpy as np

from scifact_oracle import HERE, ROOT, REPO, REVISION, COUNT, SEED, K, load_data, summary

NCELLS, NTRAIN, NITER = 256, 16384, 8
TRAIN_SEED = 20261213
VOCAB = "https://huggingface.co/lightonai/answerai-colbert-small-v1/raw/e507cd12947a2b4b52201d150967df3c19a90590/vocab.txt"


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def fit(docs, sampled):
    g = np.random.default_rng(TRAIN_SEED+1)
    batch = unit(docs[sampled].astype(np.float32))
    centers = batch[g.choice(len(batch), size=NCELLS, replace=False)].copy()
    for _ in range(NITER):
        ids = np.argmax(batch @ centers.T, axis=1)
        sums = np.zeros_like(centers)
        np.add.at(sums, ids, batch)
        empty = np.all(sums == 0, axis=1)
        sums[empty] = centers[empty]
        centers = unit(sums)
    return centers


def make_index(docs, path):
    if path.exists():
        with np.load(path) as data:
            return {k:data[k] for k in data.files}
    sampled = np.random.default_rng(TRAIN_SEED).choice(len(docs), size=NTRAIN, replace=False)
    centers = fit(docs, sampled)
    ids = np.empty(len(docs), dtype=np.int32)
    residual = np.zeros(NCELLS)
    max_norm = np.zeros(NCELLS)
    min_cos = np.ones(NCELLS)
    centers64 = centers.astype(np.float64)
    units64 = unit(centers64)
    for start in range(0, len(docs), 8192):
        batch = docs[start:start+8192].astype(np.float32)
        cell = np.argmax(batch @ centers.T, axis=1)
        ids[start:start+len(cell)] = cell
        batch64 = batch.astype(np.float64)
        norm = np.linalg.norm(batch64, axis=1)
        np.maximum.at(max_norm, cell, norm)
        np.maximum.at(residual, cell, np.linalg.norm(batch64 - centers64[cell], axis=1))
        cosine = np.einsum("ij,ij->i", batch64, units64[cell])/norm
        np.minimum.at(min_cos, cell, cosine)
    assert len(np.unique(ids)) == NCELLS
    result = dict(ids=ids, centers=centers, residual=residual, max_norm=max_norm, min_cos=min_cos)
    np.savez(path, **result)
    return result


def bounds(query, index):
    q = query.astype(np.float64)
    centers = index["centers"].astype(np.float64)
    qnorm = np.linalg.norm(q, axis=1)[:, None]
    center_dot = q @ centers.T
    norm_cap = qnorm * index["max_norm"][None, :]
    residual_cap = np.minimum(center_dot + qnorm * index["residual"][None, :], norm_cap)
    # A second independently valid angular envelope. Every member subtends
    # angle <= a around the unit center. Thus the closest it can be to q is
    # max(0, angle(q,c)-a); zero is a safe fallback for a negative cosine cap.
    angle = np.arccos(np.clip(unit(q) @ unit(centers).T, -1., 1.))
    cone = np.arccos(np.clip(index["min_cos"], -1., 1.))
    spherical_cap = np.minimum(residual_cap, norm_cap * np.maximum(0., np.cos(np.maximum(0., angle - cone))))
    # Outward margin also covers fp32 inner-product rounding in the benchmark.
    return np.argsort(-center_dot, axis=1, kind="stable"), residual_cap + 2e-5, spherical_cap + 2e-5


def coverage(rank, positions, owners, lengths, starts, ndocs, caps, tau):
    # At each probe depth use the supplied order of query positions. Within
    # each cell the original token rows remain in increasing order.
    seen = np.zeros(ndocs, dtype=bool)
    closed = np.ones(NCELLS, dtype=bool)
    total_rows = 0
    stop = {}
    unseen = {}
    full = None
    for depth in range(1, NCELLS+1):
        for qi in positions:
            cell = int(rank[qi, depth-1])
            if not closed[cell]:
                continue
            closed[cell] = False
            used = int(NCELLS - closed.sum())
            row_owners = owners[starts[cell]:starts[cell]+lengths[cell]]
            missing = np.flatnonzero(~seen)
            seen[row_owners] = True
            if seen.all():
                # The ID-set proof becomes available mid-cell upon reading
                # the first occurrence of the final previously unseen ID.
                final_offset = int(np.searchsorted(row_owners, missing).max()) + 1
                full = dict(depth=depth, token_position=int(qi), last_cell=cell, open_cells=used,
                            token_rows=total_rows+final_offset, whole_cell_rows=int(total_rows+lengths[cell]))
                for name in caps:
                    if name not in stop:
                        stop[name] = [used, full["token_rows"], "all_ids_seen"]
                break
            total_rows += int(lengths[cell])
            for name, cap in caps.items():
                if name not in stop and np.max(cap[:,closed], axis=1).sum() < tau:
                    stop[name] = [used, total_rows, "score_bound"]
        if depth in (1,4,8):
            unseen[depth] = int(ndocs-np.count_nonzero(seen))
        if full is not None:
            for d in (1,4,8):
                if d >= depth:
                    unseen[d] = 0
            break
    assert full and len(stop) == len(caps) and len(unseen) == 3
    return dict(first_complete_coverage=full, unseen_after_round=unseen, first_either=stop)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT/"build/anns-maxsim-discovery")
    ap.add_argument("--out", type=Path, default=HERE/"ivf-bounds.json")
    args = ap.parse_args()
    arrays, gt, hashes = load_data(args.cache)
    urls = {f:f"{REPO}/resolve/{REVISION}/{f}" for f in ("query_token_ids.npy", "token_ids.npy")}
    urls["tokenizer-vocab.txt"] = VOCAB
    for name,url in urls.items():
        path = args.cache/name
        if not path.exists():
            urlretrieve(url, path)
        with path.open("rb") as data:
            hashes[name] = hashlib.file_digest(data, "sha256").hexdigest()
    vocab = (args.cache/"tokenizer-vocab.txt").read_text().splitlines()
    query_ids = np.load(args.cache/"query_token_ids.npy")
    token_ids = np.load(args.cache/"token_ids.npy", mmap_mode="r")
    assert [vocab[i] for i in (1,101,102,103)] == ["[unused0]","[CLS]","[SEP]","[MASK]"]
    def lexical(i):
        term = vocab[i].removeprefix("##")
        return i not in (0,1,2,100,101,102,103) and any(
            ch not in string.punctuation and not unicodedata.category(ch).startswith("P") for ch in term)
    docs = arrays["documents"]
    index = make_index(docs, args.cache/"ivf-256-spherical-v1.npz")
    ids = index["ids"]
    lengths = np.bincount(ids, minlength=NCELLS)
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    # This layout is used only for offline oracle validation of every cell bound.
    permutation = np.argsort(ids, kind="stable")
    ordered_docs = docs[permutation].astype(np.float32)
    owners = np.repeat(np.arange(len(arrays["doclens"])), arrays["doclens"])[permutation]
    doc_offsets = np.concatenate(([0], np.cumsum(arrays["doclens"])))
    selected = np.random.default_rng(SEED).choice(len(arrays["queries"]), size=COUNT, replace=False)
    nprobes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    names = ["residual_and_norm", "plus_angular_cap", "oracle_per_cell_token_max"]
    trials = []
    first_cells = set()
    all_points = []
    for q in selected:
        qidx = int(q)
        query = arrays["queries"][qidx,:arrays["query_lens"][qidx]]
        rank, residual, angular = bounds(query, index)
        pairs = query @ ordered_docs.T
        exact_max = np.maximum.reduceat(pairs, starts, axis=1).astype(np.float64)
        del pairs
        assert np.all(exact_max <= angular) and np.all(angular <= residual + 1e-10)
        caps = (residual, angular, exact_max)
        # The public full-corpus ranking supplies the oracle identity. Re-score
        # its raw tokens to avoid using the six-decimal rounded text threshold.
        tenth = gt[(gt[:,0] == qidx) & (gt[:,2] == K)][0]
        doc = int(tenth[1])
        tokens = docs[doc_offsets[doc]:doc_offsets[doc+1]].astype(np.float32)
        tau = (query @ tokens.T).max(axis=1).sum(dtype=np.float64)
        assert np.isclose(tau, tenth[3], rtol=0, atol=2e-5)
        content = [i for i, token in enumerate(query_ids[qidx]) if lexical(token)]
        assert content and query_ids[qidx, 0] == 101
        positions = list(range(len(query)))
        first_cells.add(int(rank[0,0]))
        by_route = {name:coverage(rank, permutation_q, owners, lengths, starts, len(doc_offsets)-1,
                                 dict(zip(names,caps,strict=True)), tau) for name,permutation_q in (
            ("as_encoded", positions),
            ("content_first", content + [i for i in positions if i not in content]),
            ("only_content_routes", content))}
        closed = np.ones(NCELLS, dtype=bool)
        stop = {}
        points = {}
        mandatory = {}
        for name, cap in zip(names, caps, strict=True):
            mask = np.sum(cap, axis=0) >= tau
            mandatory[name] = [int(mask.sum()), int(lengths[mask].sum())]
        for r in range(1, NCELLS+1):
            closed[rank[:,r-1]] = False
            opened = int(NCELLS-closed.sum())
            ntokens = int(lengths[~closed].sum())
            row = dict(open_cells=opened, open_tokens=ntokens)
            for name, cap in zip(names, caps, strict=True):
                upper = float(np.max(cap[:,closed], axis=1).sum()) if closed.any() else None
                if name not in stop and (upper is None or upper < tau):
                    stop[name] = [r, opened, ntokens]
                row[name] = upper
            if r in nprobes:
                points[r] = row
            if opened == NCELLS:
                for later in nprobes:
                    if later > r:
                        points[later] = row
                break
        assert set(stop) == set(names)
        trials.append(dict(query_index=qidx, oracle_tenth=float(tau), mandatory_cells_tokens=mandatory,
                           first_stop_probe_cells_tokens=stop, grid=points, coverage=by_route))
        print(qidx, stop, flush=True)
    for r in nprobes:
        points = [trial["grid"][r] for trial in trials]
        all_points.append(dict(probes_per_token=r, median_cells=float(np.median([v["open_cells"] for v in points])),
                               median_tokens=float(np.median([v["open_tokens"] for v in points])),
                               queries_certified={name:sum(t["first_stop_probe_cells_tokens"][name][0] <= r
                                                           for t in trials) for name in names}))
    stops = {name:{key:summary([t["first_stop_probe_cells_tokens"][name][i] for t in trials])
                   for i,key in enumerate(("depth_per_query_token","open_cells","open_tokens"))} for name in names}
    must = {name:{key:summary([t["mandatory_cells_tokens"][name][i] for t in trials])
                   for i,key in enumerate(("cells","tokens"))} for name in names}
    coverage_summary = {}
    for route in trials[0]["coverage"]:
        data = [t["coverage"][route] for t in trials]
        coverage_summary[route] = dict(
            first_complete_coverage={k:summary([d["first_complete_coverage"][k] for d in data])
                                     for k in ("depth","open_cells","token_rows","whole_cell_rows")},
            unseen_after_round={r:summary([d["unseen_after_round"][r] for d in data]) for r in (1,4,8)},
            first_either={name:dict(cells=summary([d["first_either"][name][0] for d in data]),
                                    token_rows=summary([d["first_either"][name][1] for d in data]),
                                    coverage_won=sum(d["first_either"][name][2] == "all_ids_seen" for d in data))
                          for name in names})
    initial = {}
    for cell in sorted(first_cells):
        native, freq = np.unique(token_ids[ids == cell], return_counts=True)
        top = np.argsort(-freq, kind="stable")[:5]
        initial[cell] = {vocab[native[i]]:int(freq[i]) for i in top}
    report = dict(dataset=f"{REPO}/tree/{REVISION}", model="lightonai/answerai-colbert-small-v1",
                  input_hashes=hashes, corpus_documents=len(arrays["doclens"]), corpus_tokens=len(docs),
                  sampled_queries=COUNT, sample_seed=SEED, cells=NCELLS, training_tokens=NTRAIN, iterations=NITER,
                  training_seed=TRAIN_SEED, cell_sizes=summary(lengths), max_residual=summary(index["residual"]),
                  index_summary_bytes=dict(fp32_centers=int(index["centers"].nbytes),
                      fp64_per_cell_max_residual=int(index["residual"].nbytes),
                      fp64_per_cell_max_norm=int(index["max_norm"].nbytes),
                      optional_fp64_per_cell_min_cos=int(index["min_cos"].nbytes)),
                  layout="Each physical posting is one complete token row. Uniformly sample tokens without replacement, spherical Lloyd fit, assign every stored token to its maximum-dot center. Every query token ranks the same 256 centers by its unnormalized dot with the stored center. Opening depth r reads the union of the first r cells per query token; all query tokens may exploit each open cell. Unique token rows read exclude postings metadata, and do not count dot products.",
                  bound="For an unseen document every token lies in the closed cells. Sum over i of max over closed cells of the per-cell upper bound. Compare strictly below the exact 10th MaxSim score supplied by an oracle. The geometric bound is min(||q|| maxnorm, q.c+||q|| maxresidual); its tighter variant also intersects the angular envelope. The per-cell exact maxima comparison is a second oracle; obtaining them used every raw token.",
                  mandatory="Any single unopened cell whose sum across query tokens meets the threshold prevents this certificate, independent of probe order. Report counts and enclosed token rows to separate bound looseness from routing order.",
                  rounding="Geometric bounds calculated in float64 and widened by 2e-5 per query-token term for float32 dot product rounding; all 32x32x256 actual cell maxima checked. Exact here means exhaustively scored using the benchmark precision.",
                  routing_controls="All 32 query tokens, including model expansions, always contribute to the MaxSim score and all bounds. The content-first route puts lexical positions before the original remaining positions at each probe round. The content-only route retrieves cells using only positions with vocabulary IDs outside [0,1,2,100,101,102,103] whose WordPiece is not pure punctuation. This retains function words. Shared cells are read once, in first-occurrence order. Candidate coverage can stop in the middle of a physical list; afterward seen-but-unscored documents still need ranking.",
                  first_query_position="[CLS] (101) in all sampled queries", first_cell_token_histograms_top5=initial,
                  coverage_summaries=coverage_summary, stop_summaries=stops, mandatory_summaries=must,
                  probe_grid=all_points, trials=trials)
    args.out.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
