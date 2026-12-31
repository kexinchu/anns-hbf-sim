"""Measure how much private IVF work becomes provably redundant only after scoring a peer's list."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from batch_joint_probes import BATCH, CEILING, FIXED, PREFIX, SCORE_PRICE, costs, fit_gains, predict_gains, route
from batch_probe_price_events import choose_events
from batch_shared_probes import read_geometry

GRAINS = (32, 128, 0)  # zero means whole list
ARMS = ('partner', 'matched_partner', 'matched_cold')
K = 10


def freeze(root):
    sizes, rot, ctr, labels = read_geometry(root)
    train = np.load(root/'graph-v1/query.npy')
    truth = np.load(root/'graph-v1/truth.npy')
    rows = np.load(root/'data/query.npy')
    fingerprints = lambda q: {hashlib.sha256(x.tobytes()).digest() for x in q}
    assert not (fingerprints(train) & fingerprints(rows))
    cells, gaps = route(train, rot, ctr)
    fit = fit_gains(gaps, (cells[:,:,None] == labels[truth][:,None,:]).sum(2))
    cells, gaps = route(rows, rot, ctr)
    gains = predict_gains(fit, gaps)
    configs = []
    masks = []
    for start in range(0, len(rows), BATCH):
        ix = slice(start,start+BATCH)
        active = cells[ix]
        fixed = np.broadcast_to(np.arange(CEILING)<FIXED, active.shape)
        cap = costs(fixed,active,sizes)[2]
        plan = choose_events('independent',active,gains[ix],sizes,cap)[0]
        masks.append(plan)
        mandatory = np.zeros(len(sizes), bool)
        mandatory[active[:,:PREFIX]] = True
        opened = np.zeros(len(sizes), bool)
        opened[active[plan]] = True
        for j, (c,p,g) in enumerate(zip(active,plan,gains[ix])):
            eligible = np.flatnonzero(mandatory[c] & ~p)
            # No test truth or vector scores have been read. Stable ties favor the closer rank.
            b = int(eligible[np.argmax(g[eligible])]) if len(eligible) else None
            cold = None
            if b is not None:
                candidate = np.flatnonzero(~opened[c] & (np.abs(np.arange(CEILING)-b)<=3)
                    & (np.abs(sizes[c]/sizes[c[b]]-1)<=0.15))
                if len(candidate):
                    cold = min(map(int,candidate),key=lambda r:(abs(g[r]-g[b]),abs(r-b),abs(sizes[c[r]]-sizes[c[b]]),r))
            configs.append(dict(prefix=tuple(map(int,c[:PREFIX])),private=tuple(map(int,c[p & (np.arange(CEILING)>=PREFIX)])),
                                partner=None if b is None else int(c[b]),matched_partner=None if cold is None else int(c[b]),
                                matched_cold=None if cold is None else int(c[cold]),
                                partner_rank=None if b is None else b+1,cold_rank=None if cold is None else cold+1))
    return rows,labels,sizes,configs,hashlib.sha256(np.vstack(masks).tobytes()).hexdigest()


def score(root,queries,labels,sizes,configs):
    # Offline diagnostics use CPU squared L2 in float64. Grouping by cell changes neither query membership nor scan order.
    requests=defaultdict(list)
    for i,cfg in enumerate(configs):
        required=set(cfg['prefix']+cfg['private']) | {cfg[a] for a in ARMS}
        for c in required-{None}:
            requests[c].append(i)
    slot=np.load(root/'layout-v1/slot-by-id.npy',mmap_mode='r')
    order=np.argsort(slot,kind='stable')
    assert np.array_equal(slot[order],np.arange(len(labels)))
    assert np.array_equal(order,np.argsort(labels,kind='stable'))
    bounds=np.r_[0,sizes.cumsum()]
    vectors=np.load(root/'data/base.npy',mmap_mode='r')
    scores=[{} for _ in configs]
    ids={}
    for c,which in requests.items():
        ids[c]=order[bounds[c]:bounds[c+1]]
        x=np.asarray(vectors[ids[c]],dtype=np.float64)
        q=queries[which].astype(np.float64)
        dist=np.einsum('ij,ij->i',q,q)[:,None]+np.einsum('ij,ij->i',x,x)[None,:]-2*(q@x.T)
        for i,ds in zip(which,dist):
            scores[i][c]=ds
    return ids,scores


def top_values(values):
    return np.partition(values,K-1)[:K]


def ranking(parts):
    all_ids=np.concatenate([x[0] for x in parts])
    values=np.concatenate([x[1] for x in parts])
    return all_ids[np.lexsort((all_ids,values))[:K]]


def parts_for(c, grain, dist):
    length=len(dist[c])
    step=grain or length
    for start in range(0,length,step):
        yield (c,start),dist[c][start:start+step]


def evaluate_batch(batch_configs,scores,ids,sizes,truth,arm,grain,moving):
    before_loaded={}
    after_loaded={}
    count=Counter()
    private_gains=[]
    for cfg,d,gt in zip(batch_configs,scores,truth,strict=True):
        b=cfg[arm]
        prefix=[d[c] for c in cfg['prefix']]
        incumbent0=top_values(np.concatenate(prefix))
        incumbent1=incumbent0.copy() if b is None else top_values(np.r_[incumbent0,d[b]])
        count['eligible_chosen_B']+=b is not None
        count['query_kth_improved_at_prefix']+=bool(incumbent1.max()<incumbent0.max())
        reference=[(ids[c],d[c]) for c in cfg['prefix']+cfg['private']]
        full_without=ranking(reference)
        full_with=full_without if b is None else ranking(reference+[(ids[b],d[b])])
        retained0=[(ids[c],d[c]) for c in cfg['prefix']]
        retained1=list(retained0)
        for c in cfg['prefix']:
            count['scored_rows_before']+=len(d[c])
            count['scored_rows_after']+=len(d[c])
            for block,ds in parts_for(c,grain,d):
                before_loaded[block]=after_loaded[block]=len(ds)
        if b is not None:
            retained1.append((ids[b],d[b]))
            count['B_scores_charged']+=len(d[b])
            count['scored_rows_after']+=len(d[b])
            for block,ds in parts_for(b,grain,d):
                after_loaded[block]=len(ds)
        saved_q=0
        for c in cfg['private']:
            for block,ds in parts_for(c,grain,d):
                tau0=float(incumbent0.max());tau1=float(incumbent1.max())
                assert tau1<=tau0
                low=float(ds.min())
                n=len(ds)
                count['optional_rows_before_pruning']+=n
                # This exact minimum is an OFFLINE oracle. Ties at kth distance are kept for deterministic ID tie breaks.
                if low<=tau0:
                    before_loaded[block]=n
                    count['scored_rows_before']+=n
                    retained0.append((ids[c][block[1]:block[1]+n],ds))
                else:
                    count['already_prunable_rows']+=n
                if low<=tau1:
                    after_loaded[block]=n
                    count['scored_rows_after']+=n
                    retained1.append((ids[c][block[1]:block[1]+n],ds))
                elif low<=tau0:
                    saved_q+=n
                    count['newly_prunable_tiles']+=1
                if moving:
                    # Equal underlying private history in both worlds. A skipped tile cannot
                    # improve its own world's incumbent, so its oracle scores need not be charged.
                    if low<=tau0: incumbent0=top_values(np.r_[incumbent0,ds])
                    if low<=tau1: incumbent1=top_values(np.r_[incumbent1,ds])
        count['newly_prunable_score_rows']+=saved_q
        count['queries_with_new_skip']+=saved_q>0
        private_gains.append(saved_q-(0 if b is None else len(d[b])))
        assert np.array_equal(ranking(retained0),full_without)
        assert np.array_equal(ranking(retained1),full_with)
        h0=int(np.isin(full_without,gt).sum());h1=int(np.isin(full_with,gt).sum())
        assert h1>=h0
        count['hits_before']+=h0;count['hits_after']+=h1
        count['queries_gaining_truth_hits']+=h1>h0
    count['before_unique_loaded_rows']=sum(before_loaded.values())
    count['after_unique_loaded_rows']=sum(after_loaded.values())
    count['unique_loads_removed']=sum(before_loaded[k] for k in before_loaded.keys()-after_loaded.keys())
    count['unique_loads_added']=sum(after_loaded[k] for k in after_loaded.keys()-before_loaded.keys())
    count['queries_saving_more_scores_than_B']=sum(x>0 for x in private_gains)
    count['hindsight_positive_net_score_savings']=sum(max(0,x) for x in private_gains)
    score_net_saved=count['scored_rows_before']-count['scored_rows_after']
    assert score_net_saved==count['newly_prunable_score_rows']-count['B_scores_charged']
    load_net_saved=count['before_unique_loaded_rows']-count['after_unique_loaded_rows']
    assert load_net_saved==count['unique_loads_removed']-count['unique_loads_added']
    if arm!='matched_cold': assert not count['unique_loads_added']
    count['net_score_rows_saved']=score_net_saved
    count['net_distinct_rows_saved']=load_net_saved
    count['net_proxy_saved']=load_net_saved+SCORE_PRICE*score_net_saved
    count['before_proxy']=count['before_unique_loaded_rows']+SCORE_PRICE*count['scored_rows_before']
    if arm!='matched_cold':
        # All designated Bs are already mandatory for another query, so adding B cannot increase unique
        # loads. Any subset of invitations saves at most the all-invited unique rows and the sum of
        # favorable per-query score savings. These two ceilings need not hold at the same subset.
        count['perfect_invitation_subset_proxy_upper']=count['unique_loads_removed']+SCORE_PRICE*count['hindsight_positive_net_score_savings']
    return count


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    queries,labels,sizes,configs,plan_hash=freeze(args.archive)
    ids,scores=score(args.archive,queries,labels,sizes,configs)
    truth=np.load(args.archive/'data/truth.npy') # selection is frozen before test ground truth is read
    digest=lambda f:hashlib.sha256(json.dumps([cfg[f] for cfg in configs],separators=(',',':')).encode()).hexdigest()
    result=dict(corpus='LAION 1M FP32 x 512',query_count=len(queries),batch_size=BATCH,train_count=4096,
                prefix_lists=PREFIX,ranking_ceiling=CEILING,charge_per_score=SCORE_PRICE,
                packed_slot_file_sha256=hashlib.sha256((args.archive/'layout-v1/slot-by-id.npy').read_bytes()).hexdigest(),
                packing='Tile boundaries restart in each list; original GPU slot order exactly equals stable label order for every corpus ID.',
                independent_plan_sha256=plan_hash,selection_hashes={a:digest(a) for a in ARMS},
                policy='Highest training-predicted gain among own unselected top-40 lists in peer mandatory prefixes, tie by own rank.',
                cold_match='Not opened by any baseline plan in batch. For each shared B, match +/-3 ranks, +/-15% size, then nearest predicted gain.',
                matched_queries=sum(c['matched_cold'] is not None for c in configs),results={})
    rng=np.random.default_rng(20261212)
    batches=len(queries)//BATCH
    draws=rng.integers(batches,size=(4000,batches))
    for arm in ARMS:
        for grain in GRAINS:
            for moving in (False,True):
                batch_stats=[evaluate_batch(configs[i:i+BATCH],scores[i:i+BATCH],ids,sizes,truth[i:i+BATCH],arm,grain,moving)
                             for i in range(0,len(queries),BATCH)]
                summary=Counter()
                for b in batch_stats: summary.update(b)
                assert summary['hits_before']==9605
                net=np.array([s['net_proxy_saved'] for s in batch_stats])
                key=f"{arm}/{'whole_list' if not grain else str(grain)+'_rows'}/{'updated_each_tile' if moving else 'frozen_prefix'}"
                assert summary['net_proxy_saved']==net.sum()
                summary['paired_bootstrap_95_net_proxy_rows_per_query']=np.quantile(net[draws].mean(1)/BATCH,[.025,.975]).tolist()
                result['results'][key]=dict(summary)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
