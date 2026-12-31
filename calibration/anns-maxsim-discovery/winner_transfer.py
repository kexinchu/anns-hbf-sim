"""Can the token cells winning in validated seed documents predict those in other top-ten documents?"""
import hashlib
import json
import string
import unicodedata

import numpy as np
from threadpoolctl import threadpool_limits

from scifact_oracle import HERE, ROOT


SEED = 20261214
N_QUERIES = 64
N_SEEDS = 16
BUDGETS = (4096, 16384)
METHODS = ("centroid_prior", "seed_centroid", "seed_exact", "seed_exact_permuted")
STRATA = ("content", "mask", "other_control", "pure_punctuation")


def token_stratum(token_id, vocab):
    # Reproduce the lexical test in ivf_bounds.py, splitting its complement.
    if token_id == 103:
        return "mask"
    if token_id in (0, 1, 2, 100, 101, 102):
        return "other_control"
    term = vocab[token_id].removeprefix("##")
    lexical = any(ch not in string.punctuation and not unicodedata.category(ch).startswith("P")
                  for ch in term)
    return "content" if lexical else "pure_punctuation"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def centroid_seeds(similarities, present):
    # First included cell in decreasing centroid score has the best
    # centroid score among those represented in the document.
    approx = np.zeros(present.shape[1], dtype=np.float64)
    for scores in similarities:
        unassigned = np.ones(len(approx), dtype=bool)
        for cell in np.argsort(-scores, kind="stable"):
            available = present[cell] & unassigned
            approx[available] += scores[cell]
            unassigned[available] = False
            if not unassigned.any():
                break
        assert not unassigned.any()
    return np.argsort(-approx, kind="stable")[:N_SEEDS]


def evidence(query, docids, embeddings, offsets, cells):
    n = len(query)
    scores = np.empty(len(docids), dtype=np.float64)
    winners = np.empty((len(docids), n), dtype=np.int32)
    multi_cell_ties = 0
    for j, d in enumerate(docids):
        start, end = offsets[d:d+2]
        profile = query @ embeddings[start:end].astype(np.float32).T
        top = np.argmax(profile, axis=1)
        values = profile[np.arange(n), top]
        winners[j] = start + top
        scores[j] = np.sum(values, dtype=np.float64)
        ties = profile == values[:, None]
        multi_cell_ties += np.count_nonzero(
            np.any(ties & (cells[start:end] != cells[winners[j]][:, None]), axis=1))
    return scores, winners, int(multi_cell_ties)


def rankings(sim, seed_ids, scores, exact, present, permutation):
    positions = np.arange(len(sim))
    proxy = np.stack([np.where(present[:, d], sim, -np.inf).argmax(axis=1) for d in seed_ids])
    # Give the proxy and shuffle controls all seed identities and exact totals.
    # The top seed carries 16 votes, decreasing to one for the last.
    order = np.lexsort((seed_ids, -scores))
    weights = np.empty(len(seed_ids), dtype=np.int32)
    weights[order] = np.arange(len(seed_ids), 0, -1)
    ranks = {"centroid_prior": np.argsort(-sim, axis=1, kind="stable")}
    for name, view in (("seed_centroid", proxy), ("seed_exact", exact),
                       ("seed_exact_permuted", exact[:, permutation])):
        votes = np.zeros(sim.shape, dtype=np.int32)
        for w, row in zip(weights, view, strict=True):
            votes[positions, row] += w
        ranks[name] = np.lexsort((np.broadcast_to(np.arange(sim.shape[1]), sim.shape), -sim, -votes))
    return ranks, int(np.sum(proxy == exact))


def measure(ranked, cell_sizes, target_cells, in_cell):
    # One reference witness per query position and target document. A raw-token
    # budget can stop partway through a cell, in original corpus row order.
    rank = np.argsort(ranked, axis=1)
    i = np.arange(len(rank))[None, :]
    witness_cell_rank = rank[i, target_cells]
    offsets_ordered = np.cumsum(cell_sizes[ranked], axis=1) - cell_sizes[ranked]
    starts = np.take_along_axis(offsets_ordered, rank, axis=1)
    token_rank = starts[i, target_cells] + in_cell
    out = {f"cell_top{k}": (witness_cell_rank < k).sum(axis=0) for k in (1, 4)}
    out.update({f"entries_{n}": (token_rank < n).sum(axis=0) for n in BUDGETS})
    return out


def main():
    cache = ROOT / "build/anns-maxsim-discovery"
    oracle = json.loads((HERE / "scifact-oracle.json").read_text())
    with np.load(cache / "ivf-256-spherical-v1.npz") as data:
        cells = data["ids"]
        centers = data["centers"]
    embeddings = np.load(cache / "documents.npy", mmap_mode="r")
    lengths = np.load(cache / "doclens.npy")
    offsets = np.r_[0, lengths.cumsum()]
    queries = np.load(cache / "queries.npy")
    qlens = np.load(cache / "query_lens.npy")
    gt = np.loadtxt(cache / "gt_top100.tsv")
    release = json.loads((HERE/"ivf-bounds.json").read_text())["input_hashes"]
    extra_hashes = {}
    for name in ("query_token_ids.npy", "tokenizer-vocab.txt"):
        with (cache/name).open("rb") as f:
            extra_hashes[name] = hashlib.file_digest(f,"sha256").hexdigest()
        assert extra_hashes[name] == release[name]
    vocab = (cache/"tokenizer-vocab.txt").read_text().splitlines()
    query_tokens = np.load(cache/"query_token_ids.npy")
    assert [vocab[i] for i in (1,101,102,103)] == ["[unused0]","[CLS]","[SEP]","[MASK]"]
    excluded = {r["query_index"] for r in oracle["trials"]} | set(range(16))
    qids = np.random.default_rng(SEED).choice(
        sorted(set(range(len(queries))) - excluded), N_QUERIES, replace=False)
    cell_sizes = np.bincount(cells, minlength=len(centers))
    present = np.zeros((len(centers), len(lengths)), dtype=bool)
    present[cells, np.repeat(np.arange(len(lengths)), lengths)] = True
    postings = np.argsort(cells, kind="stable")
    in_cell = np.empty(len(cells), dtype=np.int32)
    in_cell[postings] = np.arange(len(cells)) - np.repeat(cell_sizes.cumsum()-cell_sizes, cell_sizes)
    rows = []
    for query_index in map(int, qids):
        q = queries[query_index, :qlens[query_index]].astype(np.float32)
        geom = q.astype(np.float64) @ centers.astype(np.float64).T
        ids = centroid_seeds(geom, present)
        score, witnesses, _ = evidence(q, ids, embeddings, offsets, cells)
        # Common derangement per query preserves cross-seed consensus and
        # each seed's cell histogram while removing position identity.
        gen = np.random.default_rng(SEED + 1000 + query_index)
        perm = gen.permutation(len(q))
        while (perm == np.arange(len(q))).any():
            perm = gen.permutation(len(q))
        predictions, seed_agree = rankings(geom, ids, score, cells[witnesses], present, perm)
        # Truth is consulted only after predictions are fixed.
        target = gt[(gt[:, 0] == query_index) & (gt[:, 2] <= 10)]
        assert len(target) == 10
        target = target[~np.isin(target[:, 1].astype(int), ids)]
        gold_ids = target[:, 1].astype(int)
        gold_score, gold, ambiguous = evidence(q, gold_ids, embeddings, offsets, cells)
        assert np.allclose(gold_score, target[:, 3], rtol=0., atol=2e-5)
        inclusion = np.asarray([token_stratum(int(i),vocab) for i in query_tokens[query_index,:len(q)]])
        by_pos = {m:measure(v, cell_sizes, cells[gold], in_cell[gold]) for m,v in predictions.items()}
        hits = {m:{k:int(values.sum()) for k,values in data.items()} for m,data in by_pos.items()}
        strata = {}
        for name in STRATA:
            keep = inclusion == name
            strata[name] = dict(positions=int(keep.sum()), witnesses=len(gold)*int(keep.sum()),
                hits={m:{k:int(values[keep].sum()) for k, values in data.items()} for m,data in by_pos.items()})
        assert sum(row["witnesses"] for row in strata.values()) == gold.size
        for m, data in hits.items():
            for k, count in data.items():
                assert sum(st["hits"][m][k] for st in strata.values()) == count
        rows.append(dict(qid=query_index, seed_ids=ids.tolist(), seed_raw_vectors=int(lengths[ids].sum()),
                         seed_token_pairs=int(lengths[ids].sum()*len(q)), unseeded_top10=gold_ids.tolist(),
                         evaluated_witnesses=int(gold.size), multicell_exact_ties=ambiguous,
                         seed_witness_matches_centroid=seed_agree, seed_witnesses=int(witnesses.size),
                         hits=hits, strata=strata))
    total = sum(r["evaluated_witnesses"] for r in rows)
    metric_names = list(rows[0]["hits"][METHODS[0]])
    counts = {m:{k:sum(r["hits"][m][k] for r in rows) for k in metric_names} for m in METHODS}
    boot = np.random.default_rng(SEED+2000).integers(N_QUERIES, size=(5000, N_QUERIES))
    denominator = np.array([r["evaluated_witnesses"] for r in rows])
    differences = {}
    for comparator in ("centroid_prior", "seed_centroid", "seed_exact_permuted"):
        differences[comparator] = {}
        for metric in metric_names:
            delta = np.array([r["hits"]["seed_exact"][metric] - r["hits"][comparator][metric] for r in rows])
            interval = np.quantile(delta[boot].sum(axis=1) / denominator[boot].sum(axis=1), [.025, .975])
            differences[comparator][metric] = dict(delta_points=100*float(delta.sum())/total,
                query_bootstrap_95_points=(100*interval).tolist(),
                better_tied_worse_queries=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())])
    subgroup = {}
    for name in STRATA:
        observations = np.asarray([r["strata"][name]["witnesses"] for r in rows])
        n = int(observations.sum())
        by_method = {m:{k:sum(r["strata"][name]["hits"][m][k] for r in rows)
                         for k in metric_names} for m in METHODS}
        gaps = {}
        boot_denominator = observations[boot].sum(axis=1)
        for metric in metric_names:
            diff = np.asarray([r["strata"][name]["hits"]["seed_exact"][metric] -
                               r["strata"][name]["hits"]["seed_centroid"][metric] for r in rows])
            usable = boot_denominator > 0
            values = diff[boot].sum(axis=1)[usable] / boot_denominator[usable]
            gaps[metric] = dict(delta_points=100*float(diff.sum())/n if n else None,
                query_bootstrap_95_points=(100*np.quantile(values,[.025,.975])).tolist() if len(values) else None)
        subgroup[name] = dict(query_positions=sum(r["strata"][name]["positions"] for r in rows),
            witnesses=n, queries_with_witnesses=int((observations>0).sum()), hits=by_method,
            exact_minus_seed_centroid=gaps)
    assert sum(g["witnesses"] for g in subgroup.values()) == total
    assert sum(g["query_positions"] for g in subgroup.values()) == sum(qlens[qids])
    for method in METHODS:
        for k in metric_names:
            assert sum(g["hits"][method][k] for g in subgroup.values()) == counts[method][k]
    report = dict(source=oracle["source"], model=oracle["model"], source_file_sha256={**oracle["file_sha256"], **extra_hashes},
        token_assignment_sha256=digest(cells), centers_sha256=digest(centers), seed=SEED, queries=N_QUERIES,
        excluded_query_ids=sorted(excluded), documents=len(lengths), corpus_tokens=len(cells), cells=len(centers),
        design="Seed every arm with the same 16 highest corpus-wide MaxSim scores on centroid replacements of all document token vectors (ties by doc row). All arms pay for fully scoring all 16 seeds with original query and token embeddings and have all seed identities and exact totals. Fit nothing on queries. Query positions include model mask expansions. Query set is sampled independently of previous oracle and cooccurrence experiments.",
        action="Forecast the owning token cell of another exact top-10 document's winner, separately for each query position. Votes use exact seed ranking weights 16 to 1, then query-centroid similarity and lower cell ID. Each seed nominates either its closest represented centroid, the cell of its actual MaxSim witness, or those same exact cells under a shared deterministic query-position derangement. The centroid_prior uses query geometry only. Correlated positions and winning documents are kept together when bootstrapping queries.",
        evaluation="Use released model top-10 solely after freezing predictions. Drop seeded documents. Recompute every remaining top-10 score from its raw embeddings and check it within 2e-5 of the release. The target witness uses the first highest-scoring stored token within the document, holding ties identical across arms. Correctness counts target-document × query-position observations.",
        cost="Identical seed payloads and scoring for all arms. cell_top1/top4 make the same number of cell predictions, which can cover unequal posting lengths. entries_N instead opens a prefix of exactly N original token posting entries per query position, allowing a final partial cell. Within each IVF cell postings are ordered by original token row. These are logical predictions and matched scalar-interaction allowances, not measured random accesses, time, new candidate recall, or deployable score certificates.",
        evaluated_witnesses=total, unseeded_winner_documents=sum(len(r["unseeded_top10"]) for r in rows),
        queries_with_unseeded_targets=sum(bool(r["unseeded_top10"]) for r in rows),
        multicell_tied_witnesses=sum(r["multicell_exact_ties"] for r in rows),
        validated_seed_vectors=sum(r["seed_raw_vectors"] for r in rows),
        validated_seed_token_pairs=sum(r["seed_token_pairs"] for r in rows),
        seed_proxy_exact_winner_agreement=sum(r["seed_witness_matches_centroid"] for r in rows)/sum(r["seed_witnesses"] for r in rows),
        hits=counts, exact_minus_comparator=differences,
        stratum_definition="Disjoint categories applied only when evaluating fixed predictions. Content follows the ivf_bounds.py WordPiece lexical rule, retaining stopwords. IDs 0,1,2,100,101,102 are other_control; only ID 103 is mask. After ## removal, terms consisting entirely of ASCII punctuation or Unicode punctuation are pure_punctuation. Every position and all arm/metric witness hits must add back to the all-position totals.",
        by_token_stratum=subgroup, query_rows=rows)
    (HERE/"winner_transfer.json").write_text(json.dumps(report, indent=2)+"\n")
    print(total, counts, differences, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
