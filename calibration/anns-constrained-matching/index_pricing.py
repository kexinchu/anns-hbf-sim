"""IVF-flat search for a top-10 subject/year matching, with a directory of attribute sublists.

Run with single-thread BLAS, e.g. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python index_pricing.py.
The adjacent probe.py supplies the common corpus loader and exact matching / dual solvers.
"""
import hashlib
import heapq
import json
from pathlib import Path
import platform

import faiss
import numpy as np
import scipy

from probe import K, Matcher, NQUERY, SEED, SHA, load, match


HERE = Path(__file__).resolve().parent
NLIST = 256
NPROBE = 32
PILOT = 64
BATCH = 64
BUDGETS = (256, 1024, 4096)
POLICIES = ("ordinary_ivf", "one_per_pair", "static_matchings", "frozen_prices", "updated_prices")


class Directory:
    def __init__(self, x, matcher):
        self.matcher = matcher
        self.npairs = matcher.a * matcher.b
        # This index contains only the training database; the test vectors never enter fitting.
        km = faiss.Kmeans(x.shape[1], NLIST, niter=12, nredo=1, seed=4721, spherical=True)
        xf = np.ascontiguousarray(x, dtype="float32")
        km.train(xf)
        self.centers = km.centroids.astype(float)
        cell = km.index.search(xf, 1)[1][:, 0]
        self.fit_assignment_hash = hashlib.sha256(cell.astype("<i4").tobytes()).hexdigest()
        # Preserve row ID order inside every IVF list and sublist for reproducible truncation.
        row = np.arange(len(x))
        sublist = cell * self.npairs + matcher.pairs
        order = np.lexsort((row, sublist))
        unique, start = np.unique(sublist[order], return_index=True)
        lengths = np.diff(np.r_[start, len(x)])
        self.groups = [(int(group // self.npairs), int(group % self.npairs), order[s:s+l])
                       for group, s, l in zip(unique, start, lengths)]
        self.for_cell = [[] for _ in range(NLIST)]
        for g, (c, _, _) in enumerate(self.groups):
            self.for_cell[c].append(g)
        cell_order = np.lexsort((row, cell))
        self.ivf_rows = np.split(cell_order, np.cumsum(np.bincount(cell, minlength=NLIST))[:-1])
        self.nrows = len(x)

    def open(self, q):
        cosine = self.centers @ q
        selected = np.argsort(-cosine, kind="stable")[:NPROBE]
        ids = [g for c in selected for g in self.for_cell[c]]
        groups = [self.groups[g] for g in ids]
        return SearchSpace(self, cosine, selected, groups)


class SearchSpace:
    def __init__(self, directory, cosine, cells, groups):
        self.directory = directory
        self.ordinary = [directory.ivf_rows[c] for c in cells]
        self.rows = [block for _, _, block in groups]
        self.lengths = np.array([len(block) for block in self.rows])
        self.pair = np.array([p for _, p, _ in groups])
        self.proxy = np.array([cosine[c] for c, _, _ in groups])
        self.nrows = sum(map(len, self.ordinary))
        assert self.nrows == sum(map(len, self.rows)) and self.nrows >= BUDGETS[-1]
        self.ranked_by_pair = {}
        # The local sublist index follows descending geometry, ties by stable cell ID.
        for g, p in enumerate(self.pair):
            self.ranked_by_pair.setdefault(int(p), []).append(g)

    def matching_heads(self, cursors, seen, max_k):
        """Find each pair's best still-available IVF centroid, without reading vector payloads."""
        d = self.directory
        m = d.matcher
        values = np.full(d.npairs, -np.inf)
        heads = np.full(d.npairs, -1)
        checks = 0
        for pair, ranked in self.ranked_by_pair.items():
            for g in ranked:
                checks += 1
                block = self.rows[g]
                while cursors[g] < len(block) and seen[block[cursors[g]]]:
                    cursors[g] += 1
                if cursors[g] < len(block):
                    heads[pair] = g
                    values[pair] = self.proxy[g]
                    break
        # For repeated disjoint hypothetical slates, the pool eventually exhausts entire
        # years. Use the largest residual feasible cardinality; the final answers still use K.
        for k in range(max_k, 0, -1):
            try:
                pairs, _ = match(values.reshape(m.a, m.b), k)
                return heads[pairs], checks, max_k-k+1
            except ValueError as error:
                if "infeasible" not in str(error):
                    raise
        raise ValueError("empty routing pool")

    def pilot(self):
        cursors = np.zeros(len(self.rows), dtype=int)
        seen = np.zeros(self.directory.nrows, dtype=bool)
        groups, checks, attempts = self.matching_heads(cursors, seen, K)
        assert len(groups) == K and attempts == 1
        anchors = np.array([self.rows[g][0] for g in groups])
        seen[anchors] = True
        extra = []
        for rows in self.ordinary:
            n = min(PILOT-len(anchors)-len(extra), len(rows))
            if n:
                extra.extend(rows[~seen[rows]][:n].tolist())
            if len(extra) + len(anchors) == PILOT:
                break
        result = np.r_[anchors, extra].astype(int)
        assert len(np.unique(result)) == PILOT
        return result, checks


def run(space, x, q, anchors, policy, truth_ids, objective):
    m = space.directory.matcher
    seen = np.zeros(len(x), dtype=bool)
    values = np.full(len(x), np.nan)
    discovery = []
    def pay(rows):
        rows = np.asarray(rows, dtype=int)
        assert len(rows) > 0 and len(np.unique(rows)) == len(rows) and not np.any(seen[rows])
        # Compute actual high precision scores only after the query's selection policy issues the read.
        values[rows] = np.einsum("ij,j->i", x[rows], q, optimize=False)
        seen[rows] = True
        discovery.extend(rows.tolist())
    pay(anchors)
    cursors = np.zeros(len(space.rows), dtype=int)
    ordinary_list = ordinary_offset = 0
    head_checks = rank_keys = match_calls = dual_calls = 0
    prices = None
    remaining_k = K
    pair_queue = []
    pair_pointer = {}
    def push_pair(p, uses):
        nonlocal head_checks, rank_keys
        ranked = space.ranked_by_pair[p]
        at = pair_pointer.get(p, 0)
        while at < len(ranked):
            g = ranked[at]
            head_checks += 1
            block = space.rows[g]
            while cursors[g] < len(block) and seen[block[cursors[g]]]:
                cursors[g] += 1
            if cursors[g] < len(block):
                heapq.heappush(pair_queue, (uses, -space.proxy[g], g, p))
                rank_keys += 1
                break
            at += 1
        pair_pointer[p] = at

    if policy == "one_per_pair":
        counts = np.bincount(m.pairs[anchors], minlength=space.directory.npairs)
        for p in space.ranked_by_pair:
            push_pair(p, counts[p])
    summary = {}
    for budget in BUDGETS:
        while len(discovery) < budget:
            need = min(BATCH, budget-len(discovery))
            if policy == "ordinary_ivf":
                rows = space.ordinary[ordinary_list]
                stop = min(len(rows), ordinary_offset+need)
                take = rows[ordinary_offset:stop]
                ordinary_offset = stop
                if ordinary_offset == len(rows):
                    ordinary_list += 1
                    ordinary_offset = 0
                take = take[~seen[take]]
                if len(take):
                    pay(take)
                continue
            if policy == "static_matchings":
                groups, checks, attempts = space.matching_heads(cursors, seen, remaining_k)
                remaining_k = len(groups)
                head_checks += checks
                match_calls += attempts
                order = np.argsort(-space.proxy[groups], kind="stable")
                take = [space.rows[g][cursors[g]] for g in groups[order][:need]]
                pay(take)
                continue
            if policy == "one_per_pair":
                # This static stream can be generated entirely before any exact score is known.
                picked = []
                while len(picked) < need:
                    uses, _, g, p = heapq.heappop(pair_queue)
                    picked.append(space.rows[g][cursors[g]])
                    cursors[g] += 1
                    push_pair(p, uses+1)
                pay(picked)
                continue
            if prices is None or policy == "updated_prices":
                prices, _ = m.dual(values, np.asarray(discovery))
                dual_calls += 1
            active = np.flatnonzero(cursors < space.lengths)
            ranks = np.argsort(-(space.proxy[active]-prices[space.pair[active]]), kind="stable")
            rank_keys += len(active)
            picked = []
            for g in active[ranks]:
                block = space.rows[g]
                while cursors[g] < len(block) and len(picked) < need:
                    r = block[cursors[g]]
                    cursors[g] += 1
                    if not seen[r]:
                        picked.append(r)
                if len(picked) == need:
                    break
            pay(picked)
        ids, achieved = m.primal(values, np.asarray(discovery))
        assert len(discovery) == budget and achieved <= objective+1e-8
        summary[str(budget)] = dict(
            regret=(objective-achieved)/K, hits=len(set(ids) & set(truth_ids)), exact=int(abs(objective-achieved)<1e-9),
            score_rows=len(discovery), directory_heads_examined=head_checks, directory_sort_keys=rank_keys,
            routing_match_calls=match_calls, routing_dual_calls=dual_calls)
    return summary


def main():
    faiss.omp_set_num_threads(1)
    allx, subjects, years, train, test = load()
    allx /= np.linalg.norm(allx, axis=1)[:, None]
    x = np.ascontiguousarray(allx[train])
    _, a = np.unique(subjects[train], return_inverse=True)
    _, b = np.unique(years[train], return_inverse=True)
    matcher = Matcher(a, b, train)
    prior = np.random.default_rng(20261212).choice(test, 256, replace=False)
    qids = np.random.default_rng(SEED).choice(np.setdiff1d(test, prior), NQUERY, replace=False)
    directory = Directory(x, matcher)
    rows = []
    for qid in qids:
        q = allx[qid]
        gold = np.einsum("ij,j->i", x, q, optimize=False)
        true_ids, best = matcher.primal(gold)
        space = directory.open(q)
        anchors, head_checks = space.pilot()
        # The two full scan oracles are used only to measure each method.
        in_pool = np.concatenate(space.ordinary)
        _, ceiling = matcher.primal(gold, in_pool)
        runs = {p: run(space, x, q, anchors, p, true_ids, best) for p in POLICIES}
        rows.append(dict(qid=int(qid), truth_ids=train[true_ids].tolist(), optimum=best,
                         directory_sublists=len(space.rows), rows_in_32_lists=space.nrows,
                         pilot_head_checks=head_checks, pool_regret=(best-ceiling)/K, runs=runs))
    # Check the standalone full-score truth against the earlier trial's independently
    # accumulated BLAS scores and per-query all-row dual certificates when present.
    prior_result = HERE/"result.json"
    prior_check = None
    if prior_result.exists():
        prior_rows = {r["qid"]: r for r in json.loads(prior_result.read_text())["details"]}
        assert all(r["qid"] in prior_rows for r in rows)
        ids_equal = sum(set(r["truth_ids"]) == set(prior_rows[r["qid"]]["head_solution_ids"]) for r in rows)
        error = max(abs(r["optimum"]/K-prior_rows[r["qid"]]["optimal_constrained_mean"]) for r in rows)
        assert ids_equal == len(rows) and error < 1e-10
        prior_check = dict(matching_optimal_id_sets=ids_equal, max_mean_objective_error=error)
    means = {}
    for budget in map(str, BUDGETS):
        means[budget] = {}
        for p in POLICIES:
            ms = [r["runs"][p][budget] for r in rows]
            means[budget][p] = {k: float(np.mean([v[k] for v in ms])) for k in ms[0]}
    comparisons = {}
    for budget in map(str, BUDGETS):
        for baseline in POLICIES[:-1]:
            delta = np.array([r["runs"][baseline][budget]["regret"]-r["runs"]["updated_prices"][budget]["regret"] for r in rows])
            boot = np.random.default_rng(4691).choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
            comparisons[budget+" vs "+baseline] = dict(
                gain=float(delta.mean()), CI95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int(sum(delta>1e-10)), ties=int(sum(abs(delta)<=1e-10)), losses=int(sum(delta< -1e-10)))
    out = dict(prior_certified_truth_crosscheck=prior_check, dataset="https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv", sha256=SHA,
               task="Constructed maximum-sum cosine matching of ten training papers, unique subject and publication year. This slate constraint is imposed by the experiment.",
               sampling="Identical 48 time-split test queries to probe.py. Excise older 256-query pilot then use seed 715223, no queries selected by outcome.",
               index=dict(training_rows=len(train),dimensions=x.shape[1],spherical_centroids=NLIST,
                          faiss_seed=4721,iterations=12,faiss_version=faiss.__version__,numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version(),
                          occupied_sublists=len(directory.groups),assignment_sha256_i32le=directory.fit_assignment_hash,
                          query_details="Score 256 centroid vectors. Access directories of the 32 best IVF lists; one contiguous posting per nonempty (list, subject, year), raw row ID order within each posting. The ordinary IVF traversal uses row ID order within each coarse list. Row orders can be implemented as two index permutations pointing at the same vectors. Routing uses only centroid scores and the selected directories; paid document scores access only selected rows. The Python trial allocates dense ID masks and score scratch arrays. Only the isolated evaluation oracle scans all corpus vectors.",
                          mean_routed_rows=float(np.mean([r["rows_in_32_lists"] for r in rows])),
                          mean_directory_entries=float(np.mean([r["directory_sublists"] for r in rows])),
                          mean_pilot_head_checks=float(np.mean([r["pilot_head_checks"] for r in rows])),
                          pool_oracle_regret=float(np.mean([r["pool_regret"] for r in rows]))),
               policies=dict(pilot="All begin with the same 64 paid rows: the highest-centroid feasible ten-pair matching (first row in each sublist), then ordinary top IVF list order until 64. One directory matching and 256 centroid inner products are common to all.",
                             ordinary_ivf="Continue down geometry-ranked coarse lists in row ID order, use every read for the feasible matching.",
                             one_per_pair="Static round-robin by pair occupancy in the accumulated plan, breaking ties by best remaining centroid, sharing same pilot.",
                             static_matchings="Repeatedly construct the highest-proxy feasible matching on unconsumed sublist heads (size 10, decreasing only if the remaining pool cannot form a full matching). Commit the next row in each selected group. Ignores every observed exact score.",
                             frozen_prices="Compute pilot matching LP dual once. Rank unexhausted sublists by centroid score minus subject/year LP prices (lambda is common); scan until budget in blocks of 64.",
                             updated_prices="Identical directory/pilot/selection batch to frozen; recompute prices from paid rows after each batch.",
                             trial_cost="128d double inner products only after scheduling, exactly equal unique paid rows per budget. Indirect directory reads, scanned metadata, LPs, and primal matchings for routing counted separately; head checks & heap push/sort-key counts exclude the shared pilot. Common evaluation-only primal calls at each reporting cutoff and administrative mask operations are excluded from routing counters. Timings, bytes, cache misses and serving latency not measured. Ground truth excluded from search."),
               raw_cosine_regret_per_item="(true best sum minus achieved feasible sum) / 10; hits are exact paper IDs in one deterministic optimum.",
               summary=means, paired_gain_over_baseline=comparisons, details=rows)
    (HERE/"index-pricing.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps({"index":out["index"],"means":means,"paired":comparisons},indent=2))


if __name__ == "__main__":
    main()
