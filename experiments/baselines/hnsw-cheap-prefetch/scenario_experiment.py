"""Causal feature access, matched memory budgets and measured-CPU cost replay."""
from pathlib import Path
import gzip,json
import numpy as np
from scenario_simulator import Config,replay_query,summarize
from budget import ledger,cache_plan,pinned_mask
R=Path(__file__).resolve().parent;OLD=R.parent/'hnsw-layout-generalization'
UPPER=np.load(OLD/'data/upper_node_mask.npy')

def load(split,limit=None):
    with gzip.open(R/f'{split}_causal.json.gz','rt') as f:q=json.load(f)[:limit]
    with gzip.open(R/f'{split}_exact_frontier.json.gz','rt') as f:e=json.load(f)[:limit]
    for a,b in zip(q,e):
        assert a['query_id']==b['query_id'];a['_gated_exact']=b['frontier_scores']
    return q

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
        self.q=q;self.vp=pages;self.pins=pins;self.s=spec;self.profile=profile;self.scores=scores
        self.graph_bytes=0;self.scored_cached=0;self.score_code_bytes=0
    def group(self,field,wi,i):
        return list(dict.fromkeys(int(self.vp[v]) for v in self.q[field][wi][i] if not self.pins[self.vp[v]]))
    def prepare(self,wi,unused_pages,unused_groups,state):
        self.exact_scored_this_wave=0
        q=self.q;s=self.s;method=s['method'];kind=s.get('timing_kind','warm')
        cold=kind=='cold';ideal=kind=='ideal'
        queue=q['queue'][wi];fn=q['frontier_nodes'][wi]
        threshold=q['queue_scores'][wi][0] if queue else float('inf')
        prefix=[];cost=0.;cached=[]
        use_exact=method=='cached_exact' or s.get('combine_cached',False)
        if use_exact and fn:
            for i,v in enumerate(fn):
                p=int(self.vp[v])
                # Gate BEFORE accessing truth: these raw bytes are already HBM-resident.
                if UPPER[v] or self.pins[p] or p in state['host']:
                    value=q['_gated_exact'][wi][i]
                    cached.append((value,i))
            self.scored_cached+=len(cached)
            self.exact_scored_this_wave=len(cached)
            ec=self.profile['exact_cache'];tag='cold' if cold else 'warm'
            if cached:cost+=ec[tag+'_intercept_us']+ec[tag+'_per_vector_us']*len(cached)
            prefix.extend(i for value,i in sorted(cached)[:s.get('new_k',1)] if value<threshold)
        if self.scores is not None and fn:
            qs,fs=self.scores[wi]
            # Corrected / train-calibrated PQ scores are in full-distance units.
            reference=threshold if method.endswith(('c','t')) else (float(qs[0]) if len(qs) else float('inf'))
            chosen=[i for i in np.argsort(fs,kind='stable') if fs[i]<s.get('gate',1.)*reference][:s.get('new_k',1)]
            prefix.extend(i for i in chosen if i not in prefix)
            mp=self.profile['models'][method]
            cost+=mp['cold_score_select_us_perwave' if cold else 'score_select_us_perwave']
            self.score_code_bytes+=(len(fn)+(0 if method.endswith(('c','t')) else len(queue)))*int(''.join(x for x in method if x.isdigit()))
        selected=[]
        if s.get('mode','hybrid')=='standalone' and self.scores is not None:
            qs,fs=self.scores[wi]
            # Among already-known candidates, only exact queue minimum can be next.
            ranked=[(float(v),1,i) for i,v in enumerate(fs)]
            if len(qs):ranked.append((float(qs[0]),0,0))
            for _,typ,i in sorted(ranked)[:s.get('new_k',1)]:
                selected.append(self.group('frontier_predictions' if typ else 'predictions',wi,i))
        else:
            selected=[self.group('frontier_predictions',wi,i) for i in prefix]
            selected+=[self.group('predictions',wi,i) for i in range(min(len(queue),s.get('queue_k',8)))]
        self.graph_bytes+=128*len(selected)
        if kind!='score_only':cost+=graph_cost(self.profile,len(selected),cold)
        candidates=list(dict.fromkeys(p for group in selected for p in group))
        if s.get('idle',False):
            busy={r['bank'] for r in state['outstanding'].values()}
            candidates=[p for p in candidates if int(self.page_bank[p]) not in busy]
        return candidates,0. if ideal else cost

def evaluate(queries,split,layout,spec,profile,flat=None):
    vp,banks=maps(layout);meta=json.loads((R/'code_metadata.json').read_text())['methods']
    m=spec['method'];mm=meta.get(m,{'ranking_scratch_bytes':1024} if m=='cached_exact' else {})
    account=ledger(spec['pool_mib'],mm);assert account['feasible']
    plan=cache_plan(account,spec.get('pin_fraction',0.));pins=pinned_mask(np.load(R/f'{layout}_train_hot_order.npy'),plan['pinned_pages'])
    ec=profile['exact_cache'];tag='cold' if spec.get('timing_kind')=='cold' else 'warm'
    full=spec.get('full_distance_cost',False)
    cfg=Config(host_cache_pages=plan['lru_pages'],exact_intercept_us=ec[tag+'_intercept_us'] if full else 0.,exact_per_vector_us=ec[tag+'_per_vector_us'] if full else 0.);rows=[]
    for qi,q in enumerate(queries):
        if flat is not None:assert int(flat['query_ids'][qi])==q['query_id']
        score=query_scores(flat,qi) if flat is not None else None
        policy=CausalPolicy(q,vp,pins,spec,profile,score);policy.page_bank=banks
        work={'demands':[[v for v in w if not pins[vp[v]]] for w in q['demands']],
              'predictions':[[] for _ in q['demands']],'compute_counts':q['compute_counts']}
        if flat is not None and spec.get('timing_kind','warm')!='ideal':
            mp=profile['models'][m];work['preparation_us']=0. if spec.get('prep_hidden',False) else mp['cold_prep_us' if spec.get('timing_kind')=='cold' else 'prep_us']
        r=replay_query(work,vp,banks,cfg,policy=policy,budget=spec['budget'])
        r['graph_metadata_bytes']=policy.graph_bytes;r['cached_exact_vectors']=policy.scored_cached
        r['code_gather_bytes']=policy.score_code_bytes
        r['pinned_vector_hits']=sum(map(len,q['demands']))-sum(map(len,work['demands']))
        rows.append(r)
    return {'spec':spec,'ledger':account,'cache_plan':plan,'summary':summarize(rows),'rows':rows}
