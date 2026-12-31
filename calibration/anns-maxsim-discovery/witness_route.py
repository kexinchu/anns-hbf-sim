"""Does a better prediction of the winning cell buy more exact top-ten documents?"""
import argparse
import json

import numpy as np

from action_fork import State, is_content, sorted_docs
from scifact_oracle import HERE, ROOT, load_data
from winner_transfer import centroid_seeds, evidence, rankings

LIMIT = 8192
FINAL_BUDGETS = (8192, 32768)
SEED = 16109


def read_ranked_cells(state, order, postings, budget):
    # Share physical vectors across positions; score each newly fetched row at all
    # positions. Each turn opens at most 256 rows of one posting in immutable layout.
    positions = np.zeros(len(order), dtype=int)
    used = np.zeros(len(postings), dtype=int)
    picked = []
    while budget:
        for qi, row in enumerate(order):
            while positions[qi] < len(row) and used[row[positions[qi]]] == len(postings[row[positions[qi]]]):
                positions[qi] += 1
            if positions[qi] == len(row):
                raise ValueError('insufficient corpus')
            cell = row[positions[qi]]
            start = used[cell]
            part = postings[cell][start:start+min(budget,256)]
            used[cell] += len(part)
            part = part[~state.fetched[part]]
            picked.append(part)
            budget -= len(part)
            if not budget:
                break
    state.ingest(np.concatenate(picked))


def contrastive_routes(routes, sim, present, seed_ids, scores, winners, components, content):
    # First and last quartile are determined by observed exact seed scores.
    ranked = np.argsort(-scores,kind='stable')
    good, poor = ranked[:4], ranked[-4:]
    gap = components[:,good].mean(axis=1)-components[:,poor].mean(axis=1)
    weight = np.maximum(0,gap[content]).astype(np.float64)
    if not weight.any():
        weight[:] = 1.
    # Allocate 32 turns deterministically in proportion to the observed score gaps.
    cdf = weight.cumsum()/weight.sum()
    positions = content[np.searchsorted(cdf,(np.arange(32)+.5)/32)]
    proxy = np.stack([np.where(present[:,d],sim,-np.inf).argmax(axis=1) for d in seed_ids])
    tested = {name:routes[name] for name in ('centroid_prior','seed_centroid','seed_exact')}
    tested['content_prior'] = routes['centroid_prior'][content]
    tested['weighted_content_prior'] = routes['centroid_prior'][positions]
    for name, view in [('contrast_proxy',proxy),('contrast_witness',winners)]:
        votes = np.zeros_like(sim,dtype=int)
        for idx in good:
            votes[np.arange(len(sim)), view[idx]] += 1
        for idx in poor:
            votes[np.arange(len(sim)), view[idx]] -= 1
        table = np.lexsort((np.broadcast_to(np.arange(sim.shape[1]),sim.shape),-sim,-votes))
        tested[name] = table[positions]
    return tested


def evaluate(s, budget, truth, scores):
    state = s.fork()
    state.verify(budget)
    ids = np.flatnonzero(state.settled)
    exact = state.raw[:, ids].sum(axis=0,dtype=np.float64)
    top = ids[sorted_docs(exact)[:10]]
    for i in np.flatnonzero(np.isin(ids,truth)):
        assert np.isclose(exact[i],scores[ids[i]],atol=3e-5,rtol=0)
    assert state.reads == state.fetched.sum()
    return dict(hits=int(np.isin(top,truth).sum()),token_rows=int(state.reads),
                scored_docs=len(ids), top10=top.tolist())


def summary(trials, cap, focal):
    methods = list(trials[0]['outcomes'][cap])
    hits = {m:np.array([r['outcomes'][cap][m]['hits'] for r in trials]) for m in methods}
    counts = {m:dict(hits=int(h.sum()),rows=sum(r['outcomes'][cap][m]['token_rows'] for r in trials))
              for m,h in hits.items()}
    rng = np.random.default_rng(174)
    comparisons = {}
    for m in methods:
        if m == focal:
            continue
        change = hits[focal]-hits[m]
        ci = np.quantile(rng.choice(change,(5000,len(change))).mean(axis=1)*10,[.025,.975])
        comparisons[m] = dict(delta_hits=int(change.sum()),better_tied_worse=[int((change>0).sum()),
                              int((change==0).sum()),int((change<0).sum())],paired95_pp=ci.tolist())
    return dict(methods=counts,exact_minus=comparisons)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--remaining', action='store_true', help='evaluate contrastive routing on every untouched query')
    args = ap.parse_args()
    cache = ROOT/'build/anns-maxsim-discovery'
    arrays, gt, hashes = load_data(cache)
    first = json.loads((HERE/'action-fork.json').read_text())
    second = json.loads((HERE/'winner_transfer.json').read_text())
    excluded = set(r['query'] for r in first['trials']) | set(r['qid'] for r in second['query_rows'])
    excluded.update(second['excluded_query_ids'])
    if args.remaining:
        previous = json.loads((HERE/'witness-route.json').read_text())
        excluded.update(r['query'] for r in previous['trials'])
    available = sorted(set(range(len(arrays['queries'])))-excluded)
    qids = available if args.remaining else np.random.default_rng(SEED).choice(available,96,replace=False)
    budgets = (*FINAL_BUDGETS,131072) if args.remaining else FINAL_BUDGETS
    query_token_ids = np.load(cache/'query_token_ids.npy')
    vocab = (cache/'tokenizer-vocab.txt').read_text().splitlines()
    with np.load(cache/'ivf-256-spherical-v1.npz') as ix:
        ids, centers = ix['ids'], ix['centers']
    lens, docs = arrays['doclens'], arrays['documents']
    offsets = np.r_[0,np.cumsum(lens)]
    owners = np.repeat(np.arange(len(lens),dtype=np.int32),lens)
    present = np.zeros((len(centers),len(lens)),dtype=bool)
    present[ids,owners] = True
    permutation = np.random.default_rng(22663).permutation(len(docs)).astype(np.int32)
    clustered = permutation[np.argsort(ids[permutation],kind='stable')]
    postings = np.split(clustered,np.cumsum(np.bincount(ids))[:-1])
    trials = []
    for qi in qids:
        q = arrays['queries'][qi,:arrays['query_lens'][qi]]
        sim = q.astype(np.float64) @ centers.astype(np.float64).T
        seeds = centroid_seeds(sim,present)
        scores, wins, _ = evidence(q,seeds,docs,offsets,ids)
        gen = np.random.default_rng(SEED+1000+qi)
        shuffle = gen.permutation(len(q))
        while np.any(shuffle==np.arange(len(q))):
            shuffle = gen.permutation(len(q))
        routes, _ = rankings(sim,seeds,scores,ids[wins],present,shuffle)
        approximate = np.stack([np.maximum.reduceat(c[ids],offsets[:-1]) for c in sim]).astype(np.float32)
        base = State(docs,offsets,owners,approximate,q,None)
        base.eligible[:] = True  # All branches can spend their budget on any document.
        seed_rows = np.concatenate([np.arange(offsets[d],offsets[d+1],dtype=np.int32) for d in seeds])
        base.ingest(seed_rows)
        base.settled[seeds] = True
        assert np.allclose(base.raw[:,seeds].sum(axis=0,dtype=np.float64),scores,rtol=0,atol=3e-5)
        if args.remaining:
            content = np.array([j for j,t in enumerate(query_token_ids[qi][:len(q)]) if is_content(vocab[t])])
            routes = contrastive_routes(routes,sim,present,seeds,scores,ids[wins],base.raw[:,seeds],content)
        # Ground truth has no influence on seeds, route, or verification priorities.
        published = gt[(gt[:,0]==qi)&(gt[:,2]<=10)]
        truth = published[:,1].astype(np.int32)
        goldscore = dict(zip(truth,published[:,3]))
        row = dict(query=int(qi),seed_rows=len(seed_rows),seed_top10_hits=int(np.isin(truth,seeds).sum()),
                   outcomes={str(b):{} for b in budgets})
        for name in (*routes,'verify_only'):
            branch = base.fork()
            if name == 'verify_only':
                branch.verify(LIMIT)
            else:
                read_ranked_cells(branch,routes[name],postings,LIMIT)
                assert branch.reads == base.reads+LIMIT
            for budget in budgets:
                group = row['outcomes'][str(budget)]
                group[name] = evaluate(branch,budget,truth,goldscore)
                assert group[name]['token_rows'] <= base.reads+LIMIT+budget
        trials.append(row)
    report = dict(release=second['source'],source_sha256=hashes,sample_seed=SEED,excluded_ids=sorted(excluded),
                  test_queries=len(trials),shared_probe_or_verify_rows=LIMIT,final_verify_row_ceilings=budgets,
                  policy='All arms pay full-corpus per-document centroid MaxSim to choose the same 16 seeds. All verify those seeds, see IDs/scores, retain exact scores and share random query-independent posting layout. Explorers share a global payload budget, issue round-robin across 32 model positions, and score all 32 positions on every fetched row. Exact witness voting is compared with the centroid proxy on the same seeds, global centroids, a common derangement of witness columns, and spending the full probe allowance verifying additional documents. The final verifier prioritizes max(observed token maximum, centroid proxy) for each unverified component. It returns top-10 over scores of fully verified documents. Verified batches leave an unused suffix when next document does not fit. Original query/MaxSim are fixed. No title/qrels leakage.',
                  scope='One study of approximate retrieval. Charged work is distinct 192-byte FP16 rows, with 32 token dots per fresh row and full logical reuse. Common centroid metadata, posting IDs, physical layout/gather costs, and decision time are not benchmarked; the score-only affinity graph GAR/Quam is not implemented. No production latency or guarantee.',
                  compatible_seed_tokens=sum(r['seed_rows'] for r in trials),outcomes={str(b):summary(trials,str(b),'contrast_witness' if args.remaining else 'seed_exact') for b in budgets},trials=trials)
    name = 'witness-route.json'
    if args.remaining:
        report['contrastive_protocol'] = ('All remaining queries after excluding previous 96 and all earlier samples. Restrict routing to wordpieces containing content; always score all 32 model positions. Each content position receives turns proportional to positive exact mean MaxSim component gap between the best and worst four of the same sixteen seed docs. Rank cells by high-quartile count minus low-quartile count, then geometric similarity and cell ID. Compare real winning cells against the closest represented centroids on the same documents, with the same turn allocation. The weighted centroid-prior comparator consumes those same position weights. exact_minus refers to contrast_witness in this run.')
        name = 'witness-contrast.json'
    (HERE/name).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['outcomes'],indent=2))


if __name__ == '__main__':
    main()
