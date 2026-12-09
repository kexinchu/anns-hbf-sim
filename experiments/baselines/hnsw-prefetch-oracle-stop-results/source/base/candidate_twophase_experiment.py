"""Causal feature access, matched memory budgets and measured-CPU cost replay."""
from pathlib import Path
from functools import lru_cache
import gzip,json
import numpy as np
from twophase_scenario_simulator import Config,replay_query,summarize
from budget import ledger,cache_plan,pinned_mask
R=Path(__file__).resolve().parent;OLD=R.parent/'hnsw-layout-generalization'
UPPER=np.load(OLD/'data/upper_node_mask.npy')

def load(split,limit=None):
    with gzip.open(R/f'{split}_causal.json.gz','rt') as f:q=json.load(f)[:limit]
    with gzip.open(R/f'{split}_exact_frontier.json.gz','rt') as f:e=json.load(f)[:limit]
    for a,b in zip(q,e):
        assert a['query_id']==b['query_id'];a['_gated_exact']=b['frontier_scores']
    return q

@lru_cache(None)
def maps(layout):
    if layout=='gorder':
        d=R.parent/'hnsw-layout-diagnosis'
        return np.load(d/'objective_long_0.npy'),np.load(d/'objective_long_0_banks.npy')
    return np.load(OLD/'layouts/porder4096_strict.npy')//8,np.load(OLD/'layouts/porder4096_strict_banks.npy')

def load_scores(split,method):
    with np.load(R/f'{split}_{method}_scores.npz') as z:return {k:z[k] for k in z.files}

def query_scores(flat,qi):
    begin,end=flat['query_wave_offsets'][qi:qi+2]
    result=[]
    for w in range(begin,end):
        a,b=flat['queue_offsets'][w:w+2];c,d=flat['frontier_offsets'][w:w+2]
        result.append((flat['queue_scores'][a:b],flat['frontier_scores'][c:d]))
    return result

def graph_cost(profile,n,cold=False):
    if not n:return 0.
    values=profile['cold_graph_us_by_parent_count' if cold else 'graph_us_by_parent_count']
    keys=sorted(map(int,values))
    if n>keys[-1]:return values[str(keys[-1])]+graph_cost(profile,n-keys[-1],cold)
    return float(np.interp(n,keys,[values[str(k)] for k in keys]))

class CausalPolicy:
    def __init__(self,q,pages,pins,spec,profile,scores=None):
        assert not (spec.get('mode')=='standalone' and spec.get('combine_cached',False)), 'standalone uses one consistent surrogate and cannot combine resident-exact priority'
        self.q=q;self.vp=pages;self.pins=pins;self.s=spec;self.profile=profile;self.scores=scores
        self.graph_bytes=0;self.scored_cached=0;self.score_code_bytes=0
        self.approx_skipped_waves=0;self.approx_scored_vectors=0;self.prep_charged_us=0.;self.prep_done=False;self.ready_frontier_skips=0
    def group(self,field,wi,i):
        return list(dict.fromkeys(int(self.vp[v]) for v in self.q[field][wi][i] if not self.pins[self.vp[v]]))
    def preissue(self,wi,state):
        if not self.s.get('two_phase',False) or not self.q['queue'][wi]:return []
        groups=[self.group('predictions',wi,i) for i in range(min(len(self.q['queue'][wi]),self.s.get('pre_queue_k',1)))]
        return list(dict.fromkeys(p for g in groups for p in g))
    def prepare(self,wi,unused_pages,unused_groups,state):
        self.exact_scored_this_wave=0
        q=self.q;s=self.s;method=s['method'];kind=s.get('timing_kind','score_only')
        cold=kind=='cold';ideal=kind=='ideal'
        queue=q['queue'][wi];fn=q['frontier_nodes'][wi];n=s.get('new_k',1)
        queue_best=float(q['queue_scores'][wi][0]) if queue else float('inf')
        if s.get('skip_ready_frontier',False) and fn and all(UPPER[v] or self.pins[self.vp[v]] or int(self.vp[v]) in state['host'] for v in fn):
            # Metadata only: defer mandatory exact scoring to the normal barrier.
            self.ready_frontier_skips+=1;self.approx_skipped_waves+=1
            groups=[self.group('predictions',wi,i) for i in range(min(len(queue),s.get('ready_queue_k',8)))]
            self.graph_bytes+=128*len(groups)
            return list(dict.fromkeys(p for g in groups for p in g)),0.

        cost=0.;cached=[];prefix=[]
        use_exact=method=='cached_exact' or s.get('combine_cached',False)
        if use_exact and fn:
            for i,v in enumerate(fn):
                p=int(self.vp[v])
                if UPPER[v] or self.pins[p] or p in state['host']:
                    cached.append((float(q['_gated_exact'][wi][i]),int(v),i))
            cached.sort(key=lambda x:(x[0],x[2]));self.scored_cached+=len(cached);self.exact_scored_this_wave=len(cached)
            ec=self.profile['exact_cache'];tag='cold' if cold else 'warm'
            if cached:cost+=ec[tag+'_intercept_us']+ec[tag+'_per_vector_us']*len(cached)
            prefix=[i for value,node,i in cached if value<queue_best][:n]
        resident={i for value,node,i in cached}
        cold_ids=[i for i in range(len(fn)) if i not in resident]
        if self.scores is not None and fn:
            qs,fs=self.scores[wi]
            if cold_ids:
                calibrated=method.endswith(('c','t'))
                best_cached=cached[0] if cached else None
                if calibrated:
                    reference=min(queue_best,best_cached[0] if best_cached else float('inf'))
                elif best_cached and best_cached[0]<queue_best:
                    reference=float(fs[best_cached[2]])
                else:reference=float(qs[0]) if len(qs) else float('inf')
                eligible=list(cold_ids) if s.get('no_gate',False) else [i for i in cold_ids if fs[i]<s.get('gate',1.)*reference]
                eligible.sort(key=lambda i:(float(fs[i]),i))
                chosen=eligible[:n]
                if calibrated and use_exact:
                    # Exact residents retain true scores; only unknown rows use PQ.
                    merged=[(value,node,i) for value,node,i in cached if value<queue_best]
                    merged.extend((float(fs[i]),int(fn[i]),i) for i in chosen)
                    prefix=[i for value,node,i in sorted(merged,key=lambda x:(x[0],x[2]))[:n]]
                else:
                    # Raw PQ/PCA: exact-known priority plus separate surrogate ranking.
                    prefix.extend(i for i in chosen if i not in prefix)
                mp=self.profile['models'][method]
                if not self.prep_done and s.get('prep_mode','deferred')=='deferred':
                    prep=mp['cold_prep_us' if cold else 'prep_us']
                    cost+=prep;self.prep_charged_us+=0. if ideal else prep;self.prep_done=True
                score_key='cold_score_select_us_perwave' if cold else 'score_select_us_perwave'
                cost+=mp.get(score_key+'_by_k',{}).get(str(n),mp[score_key])
                dim=int(''.join(x for x in method if x.isdigit()))
                references=0 if calibrated else len(queue)+int(bool(best_cached and best_cached[0]<queue_best))
                self.score_code_bytes+=(len(cold_ids)+references)*dim
                self.approx_scored_vectors+=len(cold_ids)
            else:self.approx_skipped_waves+=1
        if s.get('mode','hybrid')=='standalone' and self.scores is not None:
            qs,fs=self.scores[wi]
            ranked=[(float(v),1,i) for i,v in enumerate(fs)]
            if len(qs):ranked.append((float(qs[0]),0,0))
            selected=[self.group('frontier_predictions' if typ else 'predictions',wi,i) for value,typ,i in sorted(ranked)[:n]]
        else:
            selected=[self.group('frontier_predictions',wi,i) for i in prefix]
            selected += [self.group('predictions',wi,i) for i in range(min(len(queue),s.get('queue_k',8)))]
        self.graph_bytes+=128*len(selected)
        if kind!='score_only':cost+=graph_cost(self.profile,len(selected),cold)
        candidates=list(dict.fromkeys(p for g in selected for p in g))
        if s.get('idle',False):
            busy={x['bank'] for x in state['outstanding'].values()}
            candidates=[p for p in candidates if int(self.page_bank[p]) not in busy]
        return candidates,0. if ideal else cost

def evaluate(queries,split,layout,spec,profile,flat=None):
    vp,banks=maps(layout);meta=json.loads((R/'code_metadata.json').read_text())['methods']
    m=spec['method'];mm=meta.get(m,{'ranking_scratch_bytes':1024} if m=='cached_exact' else {})
    account=ledger(spec['pool_mib'],mm);assert account['feasible']
    plan=cache_plan(account,spec.get('pin_fraction',0.));pins=pinned_mask(np.load(R/f'{layout}_train_hot_order.npy'),plan['pinned_pages'])
    ec=profile['exact_cache'];tag='cold' if spec.get('timing_kind')=='cold' else 'warm'
    full=spec.get('full_distance_cost',False)
    cfg=Config(host_cache_pages=plan['lru_pages'],exact_cost_by_count=profile.get('common_exact',{}).get(tag+'_by_count_us') if full else None,exact_intercept_us=ec[tag+'_intercept_us'] if full else 0.,exact_per_vector_us=ec[tag+'_per_vector_us'] if full else 0.);rows=[]
    for qi,q in enumerate(queries):
        if flat is not None:assert int(flat['query_ids'][qi])==q['query_id']
        score=query_scores(flat,qi) if flat is not None else None
        policy=CausalPolicy(q,vp,pins,spec,profile,score);policy.page_bank=banks
        work={'demands':[[v for v in w if not pins[vp[v]]] for w in q['demands']],
              'predictions':[[] for _ in q['demands']],'compute_counts':q['compute_counts']}
        if flat is not None and spec.get('timing_kind','warm')!='ideal' and spec.get('prep_mode','deferred')=='upfront':
            mp=profile['models'][m];work['preparation_us']=0. if spec.get('prep_hidden',False) else mp['cold_prep_us' if spec.get('timing_kind')=='cold' else 'prep_us']
        r=replay_query(work,vp,banks,cfg,policy=policy,budget=spec['budget'])
        r['graph_metadata_bytes']=policy.graph_bytes;r['cached_exact_vectors']=policy.scored_cached
        r['code_gather_bytes']=policy.score_code_bytes
        r['ready_frontier_skips']=policy.ready_frontier_skips
        r['prepare_charged_us']=policy.prep_charged_us+work.get('preparation_us',0.)
        r['approx_skipped_waves']=policy.approx_skipped_waves;r['approx_scored_vectors']=policy.approx_scored_vectors
        r['pinned_vector_hits']=sum(map(len,q['demands']))-sum(map(len,work['demands']))
        rows.append(r)
    return {'spec':spec,'ledger':account,'cache_plan':plan,'initialization_bytes':account['code_bytes']+account['asset_bytes']+plan['pinned_prefill_bytes'],'initialization_scope':'codes+assets+train-pinned raw pages; common graph/upper state equal; not amortized into queries','cache_regime':'persistent train-hot pins plus cold per-query dynamic LRU; codes persistent','summary':summarize(rows),'rows':rows}
