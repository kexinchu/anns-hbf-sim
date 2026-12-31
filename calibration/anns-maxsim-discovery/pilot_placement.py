"""Replay a one-copy probe-region layout and query-dependent acquisition on SciFact."""
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits

from paid_page_scores import PAGE, ROW, page_union
from scifact_oracle import HERE, ROOT, load_data
from split_page_probe import K, VERIFY, shortlist


def phase_cost(mask):
    pages = np.flatnonzero(mask)
    return {"pages": len(pages), "runs": int(bool(len(pages))) + int(np.count_nonzero(np.diff(pages) > 1))}


def pilot_overlap_rule(calibration, sample):
    # Choose between two complete plans using only the shortlist and centroid nominations.
    threshold = float(np.median([r["pilot_match"] for r in calibration]))
    common = np.array([r["pilot_match"] >= threshold for r in sample])
    observed, random_mix = {}, {}
    for metric in ("hits", "pages", "runs", "dots"):
        fixed = np.array([r["arms"]["packed/packed_cell_384"][metric] for r in sample])
        personal = np.array([r["arms"]["packed/feedback_256"][metric] for r in sample])
        observed[metric] = int(np.where(common, fixed, personal).sum())
        random_mix[metric] = float(common.mean()*fixed.sum() + (1-common.mean())*personal.sum())
    return {"calibration_median_matching_docs": threshold, "common_plan_queries": int(common.sum()),
            "rule": "At or above the 64-query median overlap, use the common pilot and continue 384. Otherwise use query-specific pilots and continue 256. Exploratory analysis of the same 96 queries, not another independent test.",
            "actual_totals": observed, "expected_totals_uniform_random_same_mix": random_mix}


def run_arm(mode, pa, pb, pages, docs, owner, cells, starts, dots, sim, orig,
            desired, query_pilot, popular, gold):
    # Dots are an offline lookup. Reveal them only once both pages of a row
    # have arrived and the document is active in that phase.
    loaded = np.zeros(pages, dtype=bool)
    scored = np.zeros(len(owner), dtype=bool)
    all_active = np.ones(K, dtype=bool)
    stages = {}
    rank = np.lexsort((docs, -orig[docs]))
    width = int(mode.rsplit("_", 1)[1])

    def read(name, request, active):
        asked = page_union(pa[request], pb[request], pages)
        stages[name] = phase_cost(asked & ~loaded)
        loaded[:] |= asked
        score = loaded[pa] & loaded[pb] & active[owner] & ~scored
        stages[name]["rows_scored"] = int(score.sum())
        scored[:] |= score
        assert np.all(scored[request])

    def observed_max():
        return np.maximum.reduceat(np.where(scored, dots, -np.inf), starts, axis=1)

    def updated_order():
        missing = np.zeros((K, sim.shape[1]), dtype=bool)
        missing[owner[~scored], cells[~scored]] = True
        estimate = observed_max().astype(np.float64)
        for d, mask in enumerate(missing):
            if mask.any():
                estimate[:, d] = np.maximum(estimate[:, d], sim[:, mask].max(axis=1))
        return np.lexsort((docs, -estimate.sum(axis=0)))

    if not mode.startswith("direct"):
        selective = mode.startswith("revisit_")
        pilot = popular if mode.startswith("packed_cell") or selective else query_pilot
        read("pilot", cells == pilot[docs[owner]], all_active)
        if selective:
            # A second pilot can overturn a decision near the continuation cutoff.
            # Both controls have identical eligibility and request at most 128 documents.
            ranking_for_revisit = updated_order() if mode.startswith("revisit_updated") else rank
            ranks = np.empty(K, dtype=int)
            ranks[ranking_for_revisit] = np.arange(K)
            different = (query_pilot[docs] != popular[docs])
            unscored = ~scored & (cells == query_pilot[docs[owner]])
            eligible = np.flatnonzero(different & (np.bincount(owner[unscored], minlength=K) > 0))
            priority = np.lexsort((docs[eligible], np.abs(ranks[eligible] - (width - 0.5))))
            second_pilot = np.zeros(K, dtype=bool)
            second_pilot[eligible[priority[:128]]] = True
            read("revisit", second_pilot[owner] & (cells == query_pilot[docs[owner]]), all_active)
        if mode != "centroid_256":
            rank = updated_order()
    active = np.zeros(K, dtype=bool)
    active[rank[:width]] = True
    read("continuation", active[owner] & desired[docs[owner], cells], active)
    eligible = np.flatnonzero(active)
    partial = observed_max()[:, eligible].sum(axis=0, dtype=np.float64)
    verify = eligible[np.lexsort((docs[eligible], -partial))[:VERIFY]]
    finalists = np.zeros(K, dtype=bool)
    finalists[verify] = True
    read("verify", finalists[owner], finalists)
    final = observed_max()[:, verify].sum(axis=0, dtype=np.float64)
    result = docs[verify[np.lexsort((docs[verify], -final))[:10]]]
    hits = int(np.isin(result, gold).sum())
    assert sum(s["pages"] for s in stages.values()) == loaded.sum()
    return {"hits": hits, "pages": int(loaded.sum()), "runs": sum(s["runs"] for s in stages.values()),
            "dots": int(scored.sum() * len(sim)), "stages": stages, "top10": result.tolist()}


def experiment():
    source = json.loads((HERE / "split_page_probe.json").read_text())
    train = [r["query"] for r in source["samples"]["primary16"]["trials"]]
    test = source["samples"]["validation64"]["trials"]
    assert not set(train).intersection(r["query"] for r in test)
    cache = ROOT / "build/anns-maxsim-discovery"
    data, truth, hashes = load_data(cache)
    with np.load(cache / "ivf-256-spherical-v1.npz") as index:
        cell, centers = index["ids"], index["centers"]
    lens = data["doclens"]
    docids = np.arange(len(lens))
    owner = np.repeat(docids, lens)
    ncell = len(centers)
    counts = np.bincount(owner*ncell + cell, minlength=len(lens)*ncell).reshape(-1, ncell)
    occupied = [np.flatnonzero(c) for c in counts]
    order = np.argsort(owner*ncell + cell, kind="stable")
    cells = cell[order]
    vectors = data["documents"][order]
    votes = np.zeros_like(counts)
    for qid in train:
        q = data["queries"][qid, :data["query_lens"][qid]]
        _, _, _, nomination, _ = shortlist(q, centers, counts, occupied)
        votes[docids, nomination] += 1
    popular = votes.argmax(axis=1)
    hot = cells == popular[owner]
    address = np.arange(len(cells))
    packed_order = np.concatenate([address[hot], address[~hot]])
    packed_address = np.empty_like(address)
    packed_address[packed_order] = address
    assert np.array_equal(packed_order[packed_address], address)
    layouts = {"doc": address, "packed": packed_address}
    pages = (len(cells)*ROW+PAGE-1)//PAGE
    remaining = np.setdiff1d(np.arange(len(data["queries"])), train + [r["query"] for r in test])
    extra = np.random.default_rng(20261217).choice(remaining, size=96, replace=False)
    base_modes = ("direct_384", "direct_512", "centroid_256", "feedback_256", "packed_cell_256")
    extra_modes = ("packed_cell_320", "packed_cell_384", "packed_cell_512",
                   "revisit_frozen_256", "revisit_updated_256")
    results, additional = [], []
    for row in test + [{"query": int(q)} for q in extra]:
        qid = row["query"]
        q = data["queries"][qid, :data["query_lens"][qid]]
        docs, orig, needed, selected, sim = shortlist(q, centers, counts, occupied)
        ref = np.flatnonzero(np.isin(owner, docs))
        local = np.searchsorted(docs, owner[ref])
        starts = np.r_[0, np.cumsum(lens[docs])[:-1]]
        dots = q @ vectors[ref].astype(np.float32).T
        gt = truth[(truth[:,0] == qid) & (truth[:,2] <= 10)]
        gold = gt[:,1].astype(int)
        inside = np.isin(gold, docs)
        exact = np.maximum.reduceat(dots, starts, axis=1).sum(axis=0, dtype=np.float64)
        assert np.allclose(exact[np.searchsorted(docs, gold[inside])], gt[inside,3], rtol=0, atol=3e-5)
        trial = {"query": qid, "pilot_match": int(np.count_nonzero(selected[docs] == popular[docs])), "arms": {}}
        for layout, physical in layouts.items():
            position = physical[ref]
            pa, pb = position*ROW//PAGE, ((position+1)*ROW-1)//PAGE
            modes = base_modes + extra_modes if layout == "packed" and "methods" not in row else base_modes
            for mode in modes:
                arm = run_arm(mode, pa, pb, pages, docs, local, cells[ref], starts,
                              dots, sim, orig, needed, selected, popular, gold)
                if layout == "doc" and mode != "packed_cell_256" and "methods" in row:
                    previous = row["methods"][mode]
                    assert (arm["pages"], arm["dots"], arm["top10"]) == (
                        previous["unique_pages"], previous["token_dots"], previous["returned"])
                trial["arms"][layout + "/" + mode] = arm
        sample = results if "methods" in row else additional
        sample.append(trial)
        if len(sample) % 16 == 0:
            print("queries", len(results), len(additional), flush=True)

    def totals(sample):
        return {name: {k: sum(r["arms"][name][k] for r in sample)
                       for k in ("hits", "pages", "runs", "dots")} for name in sample[0]["arms"]}

    with (cache / "ivf-256-spherical-v1.npz").open("rb") as ix_file:
        index_hash = hashlib.file_digest(ix_file, "sha256").hexdigest()
    report = {"train_queries": train, "source_sha256": hashes,
              "index_sha256": index_hash,
              "test_queries": len(results), "candidate_count": K, "finalists": VERIFY,
              "page_bytes": PAGE, "row_bytes": ROW, "source_rows": len(cells), "moved_rows": int(hot.sum()),
              "index_note": "Raw rows stored once. Packed order is hot (one most-nominated cell per document on 16 calibration queries), then other cells; stable doc/cell order within each region. Popular ID tie uses smallest ID. An implementation needs an address directory. Its bytes, first-stage shortlist processing and execution latency are not priced.",
              "work_note": "An arm can score only complete rows in its loaded 4 KiB pages. Runs join adjacent newly needed pages within a stage, without gap overread or a maximum request size. Exact dots were computed as a masked offline lookup. Released top10 verified inside each fixed shortlist. Original four doc-layout arms must reproduce the saved page counts, dots and ordered results on every query.",
              "modes": "direct_N skips the pilot; centroid_256 pays for the query-chosen pilot and retains centroid ordering; feedback_256 pays the same pilot and updates the ordering; packed_cell_256 always pilots the training-nominated per-document cell and updates the ordering. Both layouts allow all five policies.",
              "pilot_match_docs": sum(r["pilot_match"] for r in results), "totals": totals(results), "trials": results,
              "confirmation96": {"design": "Uniform seed 20261217 from IDs disjoint from the 16 training and 64 reproduction queries, same corpus and encoder. Counts 256/320/384/512 let a cheap single pilot widen its continuation. On the packed layout, revisit modes obtain a second query-specific pilot for at most 128 eligible documents nearest the continuation rank cutoff. Frozen uses the centroid order; updated uses the first pilot scores. Both then rerank from all visible scores. Neither sees future results. Runs split at each dependency.",
                                 "totals": totals(additional), "trials": additional,
                                 "exploratory_overlap_rule": pilot_overlap_rule(results, additional)}}
    target = HERE / "pilot_placement.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(totals(additional), indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        experiment()
