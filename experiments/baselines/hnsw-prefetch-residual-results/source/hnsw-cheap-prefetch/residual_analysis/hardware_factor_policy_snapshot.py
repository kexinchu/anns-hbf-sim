"""Conditional-memory oracle factors. Future knowledge is explicit, never causal claims."""
import socket
HOST=socket.gethostname().lower()
if not (HOST.startswith('cloudsys') or HOST.split('.')[0]=='kexin-server'):raise SystemExit('remote-only experiment')
from pathlib import Path
import sys,json,copy
from collections import Counter
import numpy as np
R=Path(__file__).resolve().parent;BASE=R.parent
sys.path.insert(0,str(BASE))
import remote_experiment as E
from scenario_simulator import Config,replay_query,summarize
from budget import pinned_mask

def load_context(layout,limit=256):
    frozen=json.loads((BASE/'remote_frozen_selection.json').read_text())['selections'][layout]['16']
    entry=frozen['pq'];spec={k:v for k,v in entry.items() if k not in ('ledger','cache_plan','validation_us')}
    assert spec['method']=='pq8t' and spec['new_k']==2 and not spec['combine_cached']
    vp,banks=E.maps(layout);plan=entry['cache_plan'];pins=pinned_mask(np.load(BASE/f'{layout}_train_hot_order.npy'),plan['pinned_pages'])
    profile=json.loads((BASE/'gpu_cost_profile_optimized_frozen.json').read_text())
    cfg=Config(host_cache_pages=plan['lru_pages'],exact_cost_by_count=profile['common_exact']['warm_by_count_us'])
    qs=E.load('fresh',limit);flat=E.load_scores('fresh','pq8t')
    return dict(layout=layout,queries=qs,vp=vp,banks=banks,pins=pins,config=cfg,ledger=entry['ledger'],plan=plan,profile=profile,flat=flat,spec=spec,budget=spec['budget'],ordinary_fullpool=frozen['ordinary'])

def factor_spec(factor):
    if isinstance(factor,dict):return dict(factor)
    defaults={
      'free':dict(parent='pq',k=2,ready_gate=True),
      'measured':dict(parent='measured',k=2,ready_gate=True),
      'perfect_parent_k2':dict(parent='next',k=2,ready_gate=True),
      'ordinary':dict(parent='ordinary',k=8,ready_gate=False,queue_universe='all'),
      'conditional_full':dict(parent='original',k='all',ready_gate=False,queue_universe='all',page_filter=True,page_order='deadline'),
      'visible_page_oracle':dict(parent='original',k='all',ready_gate=False,queue_universe='all',page_filter=True,page_order='deadline')}
    return dict(name=factor,**defaults[factor])

class MeasuredPolicy(E.CausalPolicy):
    def __init__(self,*a,**kw):super().__init__(*a,**kw);self.ready_labels=[];self.stats=Counter()
    def prepare(self,wi,pages,groups,state):
        fn=self.q['frontier_nodes'][wi]
        ready=bool(fn) and all(E.UPPER[v] or self.pins[self.vp[v]] or int(self.vp[v]) in state['host'] for v in fn)
        self.ready_labels.append(ready)
        return super().prepare(wi,pages,groups,state)

class FactorPolicy:
    def __init__(self,q,vp,pins,scores,factor):
        self.q=q;self.vp=vp;self.pins=pins;self.scores=scores;self.f=factor_spec(factor)
        self.exact_scored_this_wave=0;self.stats=Counter();self.ready_labels=[]
        # Counterfactual knowledge is used only by explicitly oracle-labeled factors.
        needs_pages=self.f.get('page_filter',False) or self.f.get('page_order')=='deadline'
        self.pagewaves=[list(dict.fromkeys(int(vp[v]) for v in w if not pins[vp[v]])) for w in q['demands']] if needs_pages else []
        self.future_pages=[];self.future_parents=[]
        for wi in range(len(q['demands'])):
            stop=len(self.pagewaves) if self.f.get('horizon') is None else wi+1+self.f['horizon']
            seq=list(dict.fromkeys(p for wave in self.pagewaves[wi+1:stop] for p in wave))
            self.future_pages.append({p:i for i,p in enumerate(seq)})
            order={}
            if self.f['parent']=='future':
                for i,node in enumerate(q['parents'][wi+1:]):order.setdefault(int(node),i)
            self.future_parents.append(order)
    def neighbors(self,c,wi):
        typ,i,node,score=c
        source='predictions' if typ==0 else 'frontier_predictions'
        return self.q[source][wi][i]
    def prepare(self,wi,pages,groups,state):
        self.exact_scored_this_wave=0;f=self.f;q=self.q;fn=q['frontier_nodes'][wi];queue=q['queue'][wi]
        ready=bool(fn) and all(E.UPPER[v] or self.pins[self.vp[v]] or int(self.vp[v]) in state['host'] for v in fn)
        self.ready_labels.append(ready);self.stats['ready_waves']+=int(ready)
        qs,fs=self.scores[wi]
        qn=len(queue) if f.get('queue_universe','min')=='all' else min(1,len(queue))
        candidates=[(1,i,int(v),float(fs[i])) for i,v in enumerate(fn)]
        candidates.extend((0,i,int(queue[i]),float(qs[i])) for i in range(qn))
        ranked=sorted(candidates,key=lambda c:(c[3],c[0],c[1]))
        target=int(q['parents'][wi+1]) if f['parent']=='next' and wi+1<len(q['parents']) else None
        if f['parent']=='next' and target is not None:
            # Only immediate next-parent knowledge; all remaining slots preserve PQ order.
            ranked=sorted(ranked,key=lambda c:c[2]!=target)
        elif f['parent']=='future':
            # Entire future pop sequence; never-pop parents remain as stable padding.
            future=self.future_parents[wi]
            ranked=sorted(ranked,key=lambda c:future.get(c[2],float('inf')))
            if f.get('drop_never_parent',False):ranked=[c for c in ranked if c[2] in future]
        elif f['parent']=='original':
            ranked=sorted(candidates,key=lambda c:(c[0],c[1]))
        if f['parent']=='ordinary' or (f.get('ready_gate',True) and ready):
            selected=[(0,i,int(v),float(qs[i])) for i,v in enumerate(queue[:8])]
            self.stats['queue_fallback_waves']+=1
        else:selected=ranked if f.get('k',2)=='all' else ranked[:int(f.get('k',2))]
        self.stats['selected_parents']+=len(selected)
        raw=list(dict.fromkeys(int(self.vp[v]) for c in selected for v in self.neighbors(c,wi) if not self.pins[self.vp[v]]))
        future=self.future_pages[wi];self.stats['candidate_pages_before_filter']+=len(raw)
        if f.get('page_filter',False):raw=[p for p in raw if p in future]
        self.stats['candidate_pages_after_filter']+=len(raw)
        if f.get('page_order','original')=='deadline':raw=sorted(raw,key=lambda p:future.get(p,float('inf')))
        # Future labels below are ex-post counters only, after selection/order is complete.
        if wi+1<len(q['parents']):
            actual=int(q['parents'][wi+1]);covered=any(c[2]==actual for c in candidates)
            self.stats['nextparent_opportunities']+=1;self.stats['nextparent_covered']+=int(covered)
            self.stats['nextparent_only_extra_queue']+=int(not covered and actual in queue)
            self.stats['selected_nextparent']+=int(any(c[2]==actual for c in selected))
        return raw,0.

def make_case(context,qi,factor):
    q=context['queries'][qi];vp=context['vp'];pins=context['pins'];f=factor_spec(factor)
    assert int(context['flat']['query_ids'][qi])==q['query_id']
    scores=E.query_scores(context['flat'],qi)
    if f['parent']=='measured':policy=MeasuredPolicy(q,vp,pins,context['spec'],context['profile'],scores);policy.page_bank=context['banks']
    else:policy=FactorPolicy(q,vp,pins,scores,f)
    work={'demands':[[v for v in w if not pins[vp[v]]] for w in q['demands']], 'predictions':[[] for _ in q['demands']],'compute_counts':q['compute_counts']}
    return work,policy

def run_factor(context,factor):
    rows=[]
    for qi,q in enumerate(context['queries']):
        work,policy=make_case(context,qi,factor)
        row=replay_query(work,context['vp'],context['banks'],context['config'],policy=policy,budget=context['budget'])
        row.update(policy.stats);row['query_id']=q['query_id'];row['ready_labels']=policy.ready_labels
        rows.append(row)
    summary=summarize([{k:v for k,v in row.items() if k!='ready_labels'} for row in rows])
    return dict(factor=factor_spec(factor),layout=context['layout'],ledger=context['ledger'],cache_plan=context['plan'],budget=context['budget'],summary=summary,rows=rows)
