"""Test whether token-position transfer is specific to exact Top-10 documents, at one fixed budget."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from winner_transfer import (HERE, ROOT, SEED, STRATA, centroid_seeds, digest, evidence, measure,
                             rankings, token_stratum)


CONTROL_SEED = 20261215
BUDGET = "entries_16384"
ARMS = ("seed_centroid", "seed_exact")


def match_controls(target, excluded, lengths, qid):
    # Random order breaks length ties reproducibly, without score information.
    pool = np.random.default_rng(CONTROL_SEED + qid).permutation(len(lengths))
    pool = pool[~np.isin(pool, excluded)]
    controls = []
    for doc in target:
        index = np.abs(lengths[pool] - lengths[doc]).argmin()
        controls.append(int(pool[index]))
        pool = np.delete(pool, index)
    result = np.asarray(controls, dtype=int)
    assert not np.isin(result, excluded).any() and len(np.unique(result)) == len(target)
    return result


def run():
    previous = json.loads((HERE / "winner_transfer.json").read_text())
    cache = ROOT / "build/anns-maxsim-discovery"
    with np.load(cache / "ivf-256-spherical-v1.npz") as z:
        cells, centers = z["ids"], z["centers"]
    assert digest(cells) == previous["token_assignment_sha256"]
    assert digest(centers) == previous["centers_sha256"]
    corpus = np.load(cache / "documents.npy", mmap_mode="r")
    lengths = np.load(cache / "doclens.npy")
    offsets = np.r_[0, lengths.cumsum()]
    sizes = np.bincount(cells, minlength=len(centers))
    present = np.zeros((len(centers), len(lengths)), dtype=bool)
    present[cells, np.repeat(np.arange(len(lengths)), lengths)] = True
    order = np.argsort(cells, kind="stable")
    in_cell = np.empty(len(cells), dtype=np.int32)
    in_cell[order] = np.arange(len(cells)) - np.repeat(sizes.cumsum()-sizes, sizes)
    queries = np.load(cache / "queries.npy")
    qlens = np.load(cache / "query_lens.npy")
    tokens = np.load(cache / "query_token_ids.npy")
    vocab = (cache / "tokenizer-vocab.txt").read_text().splitlines()
    truth = np.loadtxt(cache / "gt_top100.tsv")
    rows = []
    for original in previous["query_rows"]:
        qid = original["qid"]
        q = queries[qid,:qlens[qid]].astype(np.float32)
        sim = q.astype(np.float64) @ centers.astype(np.float64).T
        seeds = centroid_seeds(sim, present)
        assert np.array_equal(seeds, original["seed_ids"])
        seed_scores, seed_tokens, _ = evidence(q, seeds, corpus, offsets, cells)
        predictions, _ = rankings(sim, seeds, seed_scores, cells[seed_tokens], present,
                                   np.arange(len(q)))
        # Both prediction rankings are frozen before reading target labels.
        reference = truth[truth[:,0] == qid]
        assert len(reference) == 100
        target = reference[(reference[:,2] <= 10) & ~np.isin(reference[:,1].astype(int),seeds)]
        winners = target[:,1].astype(int)
        assert np.array_equal(winners, original["unseeded_top10"])
        exclude = np.r_[reference[:,1].astype(int), seeds]
        controls = match_controls(winners, exclude, lengths, qid)
        labels = np.asarray([token_stratum(int(i),vocab) for i in tokens[qid,:len(q)]])
        counts = {}
        ties = {}
        for name, selected in (("winner",winners),("control",controls)):
            scores, locations, ties[name] = evidence(q, selected, corpus, offsets, cells)
            if name == "winner":
                assert np.allclose(scores,target[:,3],rtol=0.,atol=2e-5)
            else:
                assert np.all(scores <= reference[reference[:,2]==100,3][0] + 2e-5)
            hits = {a:measure(predictions[a],sizes,cells[locations],in_cell[locations])[BUDGET]
                    for a in ARMS}
            by_position = {}
            for label in (*STRATA, "all"):
                keep = labels == label if label != "all" else np.ones(len(labels),dtype=bool)
                by_position[label] = dict(n=len(selected)*int(keep.sum()),
                                          **{a:int(hits[a][keep].sum()) for a in ARMS})
                if name == "winner":
                    check = original["hits"] if label == "all" else original["strata"][label]["hits"]
                    assert all(by_position[label][a] == check[a][BUDGET] for a in ARMS)
            for field in ("n", *ARMS):
                assert sum(by_position[l][field] for l in STRATA) == by_position["all"][field]
            counts[name] = by_position
        rows.append(dict(qid=qid,winner_ids=winners.tolist(),control_ids=controls.tolist(),
            length_abs_difference=np.abs(lengths[winners]-lengths[controls]).tolist(),
            ambiguous_ties=ties,counts=counts))

    groups = {}
    boot = np.random.default_rng(CONTROL_SEED).integers(len(rows), size=(5000,len(rows)))
    for label in (*STRATA, "all"):
        denominator = np.array([r["counts"]["winner"][label]["n"] for r in rows])
        assert all(r["counts"]["winner"][label]["n"]==r["counts"]["control"][label]["n"] for r in rows)
        n = int(denominator.sum())
        rep_n = denominator[boot].sum(axis=1)
        viable = rep_n > 0
        summary = {"witnesses_each":n}
        improvements = {}
        for cohort in ("winner","control"):
            counts = {a:np.array([r["counts"][cohort][label][a] for r in rows]) for a in ARMS}
            delta = counts["seed_exact"] - counts["seed_centroid"]
            improvements[cohort] = delta
            summary[cohort] = dict(hits={a:int(cs.sum()) for a,cs in counts.items()},
                hit_rate={a:float(cs.sum()/n) for a,cs in counts.items()},
                exact_minus_centroid_pp=float(100*delta.sum()/n))
        dd = improvements["winner"] - improvements["control"]
        distances = 100*dd[boot].sum(axis=1)[viable] / rep_n[viable]
        summary["difference_in_differences_pp"] = float(100*dd.sum()/n)
        summary["query_bootstrap_95_pp"] = np.quantile(distances,[.025,.975]).tolist()
        groups[label] = summary
    length_delta = np.asarray([d for r in rows for d in r["length_abs_difference"]])
    result = dict(source=previous["source"], model=previous["model"], token_assignment_sha256=digest(cells),
        paired_with="winner_transfer.json", query_seed=SEED, control_selection_seed=CONTROL_SEED,
        n_queries=len(rows), pairs=len(length_delta), exactly_length_matched=int((length_delta==0).sum()),
        maximum_length_difference=int(length_delta.max()),
        control_selection="For each unseeded release top-10 in its official rank order, pick the closest token-length document from outside all published top-100 and all 16 seed documents. Use a deterministic independent random permutation to break ties. Sample without replacement within a query. Labels determine evaluation cohorts only, after replaying the unchanged seed and forecast policy.",
        scope="Each paired document contributes the same query positions at 16,384 raw posting entries per position. Count a success if that document's true winning original token lies within the predicted postings. Difference-in-differences = (exact-seed-witness policy minus same-seed centroid policy) on winners, minus the same gain on controls. Bootstrap 5,000 times by whole query, conditional on this one fixed negative sample. Matching conditions only on query and token length; corpus row order and topical/lexical features may differ. This diagnostic does not measure document ranking, candidate discovery recall, or latency.",
        multicell_witness_ties={c:sum(r["ambiguous_ties"][c] for r in rows) for c in ("winner","control")},
        by_token_stratum=groups, query_rows=rows)
    (HERE/"winner_specificity.json").write_text(json.dumps(result, indent=2)+"\n")
    for name,s in groups.items():
        print(name,s["witnesses_each"],s["winner"]["exact_minus_centroid_pp"],
              s["control"]["exact_minus_centroid_pp"],s["difference_in_differences_pp"],s["query_bootstrap_95_pp"])


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
