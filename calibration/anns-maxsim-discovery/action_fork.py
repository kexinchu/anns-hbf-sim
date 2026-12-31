"""Counterfactual MaxSim budget splits using real inverted and forward token rows."""
import argparse
import json
import string
import unicodedata
from pathlib import Path

import numpy as np

from ivf_bounds import NCELLS, make_index
from scifact_oracle import COUNT, HERE, K, ROOT, SEED, load_data

DEVELOPMENT_SEED = SEED
TEST_SEED = 74981
SLOT, PREFIX, FINAL = 2048, 4096, 8192
PLANS = ('AA', 'AB', 'BA', 'BB')
FEATURES = ('fraction_top32_proxy_seen', 'score_gap_10_32', 'eligible_count')


def is_content(term):
    return not term.startswith('[') and any(c not in string.punctuation and
        not unicodedata.category(c).startswith('P') for c in term.removeprefix('##'))


def sorted_docs(score):
    return np.argsort(-score, kind='stable')


def route(centroid_score, content, postings, needed):
    order = np.argsort(-centroid_score[content], axis=1, kind='stable')
    # Read up to 256 new rows per cell per round; each cell occurs once in the order.
    # The row order within each cell is a fixed permutation shared by all queries.
    selected = list(dict.fromkeys(order.T.ravel().tolist()))
    chunks = []
    total = 0
    for offset in range(0, max(map(len, postings)), 256):
        for cell in selected:
            part = postings[cell][offset:offset+256]
            if len(part):
                chunks.append(part)
                total += len(part)
                if total >= needed:
                    return np.concatenate(chunks)
    raise ValueError('insufficient rows')


class State:
    def __init__(self, docs, offsets, owners, prior, query, stream):
        self.docs, self.offsets, self.owners = docs, offsets, owners
        self.prior, self.query, self.stream = prior, query, stream
        self.raw = np.full_like(prior, -np.inf)
        self.eligible = np.zeros(prior.shape[1], dtype=bool)
        self.settled = np.zeros_like(self.eligible)
        self.fetched = np.zeros(len(docs), dtype=bool)
        self.cursor = 0
        self.reads = 0

    def fork(self):
        clone = object.__new__(State)
        clone.__dict__ = self.__dict__.copy()
        for key in ('raw', 'eligible', 'settled', 'fetched'):
            setattr(clone, key, getattr(self, key).copy())
        return clone

    def ingest(self, rows):
        if not len(rows):
            return
        assert not self.fetched[rows].any()
        rows = np.sort(rows)
        owners = self.owners[rows]
        ids, starts = np.unique(owners, return_index=True)
        pair_scores = self.query @ self.docs[rows].astype(np.float32).T
        updated = np.maximum.reduceat(pair_scores, starts, axis=1)
        self.raw[:, ids] = np.maximum(self.raw[:, ids], updated)
        self.fetched[rows] = True
        self.eligible[ids] = True
        self.reads += len(rows)

    def explore(self, budget):
        # All arms can reuse already fetched token vectors, including forward reads.
        while budget:
            part = self.stream[self.cursor:self.cursor+budget]
            if not len(part):
                raise ValueError('route too short')
            self.cursor += len(part)
            rows = part[~self.fetched[part]]
            self.ingest(rows)
            budget -= len(rows)

    def score(self):
        value = np.maximum(self.raw, self.prior).sum(axis=0, dtype=np.float64)
        value[self.settled] = self.raw[:, self.settled].sum(axis=0, dtype=np.float64)
        value[~self.eligible] = -np.inf
        return value

    def verify(self, budget):
        priority = sorted_docs(self.score())
        chosen, chunks = [], []
        for doc in priority:
            if not self.eligible[doc]:
                break
            if self.settled[doc]:
                continue
            rows = np.arange(self.offsets[doc], self.offsets[doc+1], dtype=np.int32)
            rows = rows[~self.fetched[rows]]
            # Keep priority fixed within this batch; leave the unused suffix of the
            # budget idle when the next document would not fit as a whole.
            if len(rows) > budget:
                break
            chosen.append(doc)
            budget -= len(rows)
            chunks.append(rows)
        if chosen:
            self.ingest(np.concatenate(chunks))
            self.settled[chosen] = True

    def action(self, code, budget):
        if code == 'A':
            self.explore(budget)
        else:
            self.verify(budget)

    def finish(self, truth, gt_scores):
        before = self.reads
        self.verify(FINAL)
        ids = np.flatnonzero(self.settled)
        scores = self.raw[:, ids].sum(axis=0, dtype=np.float64)
        top = ids[sorted_docs(scores)[:K]]
        assert len(top) == K
        # Verify the published scores wherever this run scored a published winner.
        for doc, score in zip(ids, scores):
            if doc in gt_scores:
                assert abs(score-gt_scores[doc]) < 3e-5, (doc, score, gt_scores[doc])
        assert self.reads == self.fetched.sum() and self.reads <= PREFIX + 2*SLOT + FINAL
        return dict(hits=int(np.isin(top, truth).sum()), rows=self.reads,
                    final_rows=self.reads-before, verified=len(ids), top10=top.tolist())


def choose_rule(trials):
    # Train a single threshold before evaluation. Deterministic ties favour a fixed plan.
    scores = np.asarray([[r['plans'][p]['hits'] for p in PLANS] for r in trials])
    idx = int(np.argmax(scores.sum(axis=0)))
    best = int(scores[:,idx].sum())
    rule = dict(default=PLANS[idx])
    for feature in FEATURES:
        xs = np.asarray([r['features'][feature] for r in trials])
        for threshold in np.unique(np.quantile(xs, [.25, .5, .75])):
            left = xs <= threshold
            if left.all() or not left.any():
                continue
            a, b = np.argmax(scores[left].sum(axis=0)), np.argmax(scores[~left].sum(axis=0))
            hits = int(scores[left,a].sum() + scores[~left,b].sum())
            if hits > best:
                best = hits
                rule = dict(default=PLANS[idx], feature=feature, threshold=float(threshold),
                            left=PLANS[a], right=PLANS[b])
    return rule


def decide(rule, r):
    if 'feature' not in rule:
        return rule['default']
    return rule['left'] if r['features'][rule['feature']] <= rule['threshold'] else rule['right']


def summarize(runs, rule):
    plans = {p:[r['plans'][p] for r in runs] for p in PLANS}
    plans['rule'] = [r['plans'][decide(rule,r)] for r in runs]
    arms = {p:dict(hits=sum(v['hits'] for v in vs), rows=sum(v['rows'] for v in vs),
                   verified=sum(v['verified'] for v in vs)) for p,vs in plans.items()}
    h = np.asarray([[r['plans'][p]['hits'] for p in PLANS] for r in runs])
    delta = np.asarray([a['hits']-b['hits'] for a,b in zip(plans['rule'], plans[rule['default']])])
    bootstrap = np.random.default_rng(6468).choice(delta, (5000,len(delta))).mean(axis=1)/K
    return dict(queries=len(runs), possible=K*len(runs), arms=arms,
                clairvoyant_hits=int(h.max(axis=1).sum()), same_all_four=int((h.min(axis=1)==h.max(axis=1)).sum()),
                all_explore_beats_all_verify=int((h[:,0]>h[:,3]).sum()),
                all_verify_beats_all_explore=int((h[:,0]<h[:,3]).sum()),
                AB_beats_BA=int((h[:,1]>h[:,2]).sum()), BA_beats_AB=int((h[:,2]>h[:,1]).sum()),
                rule_minus_dev_fixed_paired95_recall=np.quantile(bootstrap,[.025,.975]).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=ROOT/'build/anns-maxsim-discovery')
    ap.add_argument('--out', type=Path, default=HERE/'action-fork.json')
    args = ap.parse_args()
    arrays, gt, hashes = load_data(args.cache)
    docs, lens = arrays['documents'], arrays['doclens']
    offsets = np.r_[0,np.cumsum(lens)]
    owners = np.repeat(np.arange(len(lens),dtype=np.int32),lens)
    ix = make_index(docs,args.cache/'ivf-256-spherical-v1.npz')
    ids = ix['ids']
    # Stable hashing permutation simulates an immutable inverted layout independent of all queries.
    perm = np.random.default_rng(22663).permutation(len(docs)).astype(np.int32)
    clustered = perm[np.argsort(ids[perm],kind='stable')]
    postings = np.split(clustered,np.cumsum(np.bincount(ids))[:-1])
    assert len(postings) == NCELLS
    vocab = (args.cache/'tokenizer-vocab.txt').read_text().splitlines()
    tids = np.load(args.cache/'query_token_ids.npy')
    development = np.random.default_rng(DEVELOPMENT_SEED).choice(len(tids), COUNT, replace=False)
    test = np.random.default_rng(TEST_SEED).choice(np.setdiff1d(np.arange(len(tids)),development), 64, replace=False)
    runs = []
    for qi in np.r_[development,test]:
        query = arrays['queries'][qi,:arrays['query_lens'][qi]]
        cscore = query @ ix['centers'].T
        content = [i for i,tok in enumerate(tids[qi][:len(query)]) if is_content(vocab[tok])]
        stream = route(cscore,content,postings,PREFIX + 4*SLOT)
        # Per-document maximum over its occupied centroids. A proxy, never an upper bound.
        prior = np.stack([np.maximum.reduceat(c[ids], offsets[:-1]) for c in cscore])
        s = State(docs,offsets,owners,prior,query,stream)
        s.explore(PREFIX)
        published = gt[(gt[:,0]==qi)&(gt[:,2]<=K)]
        truth = published[:,1].astype(np.int32)
        known = dict(zip(truth,published[:,3]))
        proxy_order = sorted_docs(prior.sum(axis=0,dtype=np.float64))
        ranking = np.sort(s.score())[::-1]
        row = dict(query=int(qi), features=dict(fraction_top32_proxy_seen=float(s.eligible[proxy_order[:32]].mean()),
                  score_gap_10_32=float(ranking[9]-ranking[31]),eligible_count=int(s.eligible.sum())), plans={})
        for first in 'AB':
            branch = s.fork()
            branch.action(first,SLOT)
            for second in 'AB':
                child = branch.fork()
                child.action(second,SLOT)
                row['plans'][first+second] = child.finish(truth,known)
        runs.append(row)
    rule = choose_rule(runs[:COUNT])
    result = dict(source_sha256=hashes, initial_rows=PREFIX, action_rows_cap=SLOT, final_rows_cap=FINAL,
                  fp16_bytes_per_row=2*docs.shape[1], test_seed=TEST_SEED, rule=rule,
                  dev=summarize(runs[:COUNT],rule), test=summarize(runs[COUNT:],rule), trials=runs,
                  scope='One 256-cell SciFact index. A reads scheduled inverted token rows and scores all query positions. B completes documents in current score order. All arms share initial and final stages, full centroid proxy, exact token cache, and the same row ceiling. Unspent verification suffix is idle. Costs here count distinct 96D FP16 vectors, exclude IDs, the resident centroid summary, gather/locality, random access, and controller time; this is a budget diagnostic, not latency or a guaranteed search algorithm.')
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('rule','dev','test')},indent=2))


if __name__ == '__main__':
    main()
