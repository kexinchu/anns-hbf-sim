"""Find a feasible set of hit-only HNSW expansions by matching targets to earlier donors."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parent
waves = json.loads((ROOT / 'hns_trace.json').read_text())
all_ids = sorted({v for q in waves for w in q for v in w})
times = np.full((len(all_ids), len(waves)), 1000, dtype=np.int16)
ids = {v: i for i, v in enumerate(all_ids)}
groups = []
for qi, query in enumerate(waves):
    for wi, wave in enumerate(query):
        rows = [ids[v] for v in wave]
        times[rows, qi] = wi
        if rows and wi:
            groups.append((qi, wi, rows))

def match(targets):
    graph_rows = []
    graph_cols = []
    is_donor = np.ones(len(all_ids), dtype=bool)
    is_donor[list(targets)] = False
    for row, (v, queries) in enumerate(targets.items()):
        mask = is_donor.copy()
        for qi in queries:
            mask &= times[:, qi] < times[v, qi]
        cols = np.flatnonzero(mask)
        if not len(cols):
            return None
        graph_rows.extend([row] * len(cols))
        graph_cols.extend(cols)
    graph = csr_matrix((np.ones(len(graph_rows),dtype=bool),(graph_rows,graph_cols)),shape=(len(targets),len(all_ids)))
    partners = maximum_bipartite_matching(graph, perm_type='column')
    if min(partners) < 0:
        return None
    return [[all_ids[v],all_ids[p]] for v,p in zip(targets,partners)]

def candidate(rng):
    # Each query pays its large early expansions. Reserve smaller, later waves as targets.
    allowed = []
    for qi, q in enumerate(waves):
        desired = set()
        for wi,w in sorted(enumerate(q), key=lambda t: len(t[1])*(1+rng.uniform(-.10,.10))):
            if not w or wi < 2: continue
            trial = desired | {wi}
            spare = 0
            for j,wave in enumerate(q):
                spare += len(wave)*(-1 if j in trial else 1)
                if spare < 0: break
            if spare >= 0: desired = trial
        allowed.append(desired)
    selected = [g for g in groups if g[1] in allowed[g[0]]]
    # Remove a small number of expensive/shared waves until all target vectors can be paired.
    while selected:
        targets = defaultdict(list)
        for qi,_,vs in selected:
            for v in vs: targets[v].append(qi)
        partners=match(targets)
        if partners is not None:
            # Restore every remaining small wave for which the full matching stays feasible.
            used={(g[0],g[1]) for g in selected}
            extra=sorted((g for g in groups if (g[0],g[1]) not in used),
                         key=lambda g:len(g[2])*rng.uniform(.75,1.25))
            for group in extra:
                qi,_,vs=group
                for v in vs: targets[v].append(qi)
                updated=match(targets)
                if updated is not None:
                    partners=updated
                    selected.append(group)
                else:
                    for v in vs:
                        targets[v].pop()
                        if not targets[v]: del targets[v]
            return selected, partners
        weights=[sum(len(targets[v])**2 for v in vs)*rng.uniform(.6,1.5) for _,_,vs in selected]
        selected.pop(int(np.argmax(weights)))
    return [], []

if __name__ == '__main__':
    best=0
    for seed in range(16):
        selected,pairs=candidate(np.random.default_rng(seed))
        if len(selected)>best:
            best=len(selected)
            (ROOT/'hns_latency_pairs.json').write_text(json.dumps(pairs))
            print(seed,best,len(pairs),flush=True)
