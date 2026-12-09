"""One shared resource budget and paired query arrivals; remote-only replay adapter."""
import socket,sys,json,time,hashlib,bisect
from pathlib import Path
from functools import lru_cache
from dataclasses import fields
import numpy as np
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
D=Path(__file__).resolve().parents[1]/'multiquery';R=D.parent
sys.path.insert(0,str(D))
sys.path.insert(0,str(R));sys.path.insert(0,str(R/'concurrent_analysis'))
import candidate_twophase_experiment as E
from shared_simulator import Config,run_stream
from shared_load_ledger import shared_ledger
from budget import cache_plan,pinned_mask
from arrivals import make_stream
from load_metrics import stream_metrics,closed_loop_metrics

@lru_cache(None)
def data(split):
    return E.load(split),E.load_scores(split,'pq8t')
@lru_cache(None)
def profile(path):
    return json.loads(Path(path).read_text())
def run_case(split,layout,spec,gpu_mode,rate,seed,limit=None,warmup_cycles=1,measure_cycles=4,
             max_active=32,global_spec_window=512,closed_loop=False,gpu_profile_path=None,
             policy_profile_path=None,config_overrides=None,bootstrap_reps=0,include_upper=True,oracle_mode="causal",reclaim_codes=False,zero_prediction_cost=True,lookahead=2,oracle_start="l0_only",instant_prediction=False):
    assert oracle_mode in ("causal","owner_filter","future","no_hbf","proposal")
    if oracle_mode=="proposal":assert instant_prediction and zero_prediction_cost
    if reclaim_codes or instant_prediction or oracle_mode in ("future","no_hbf"):assert zero_prediction_cost
    assert lookahead in (1,2,4,8,16,32,64,128)
    assert oracle_start in ("l0_only","admission")
    started=time.perf_counter();queries,flat=data(split);queries=queries if limit is None else queries[:limit]
    s=dict(spec);s['combine_cached']=False
    if oracle_mode=='proposal':assert not s.get('idle',False),'merged proposal oracle requires idle=False'
    vp,banks=E.maps(layout);account=shared_ledger('ordinary' if reclaim_codes else s['method'],s.get('pool_mib',16),max_active,global_spec_window)
    plan=cache_plan(account['incremental'],s.get('pin_fraction',0.))
    pins=pinned_mask(np.load(R/f'{layout}_train_hot_order.npy'),plan['pinned_pages'])
    pp=Path(policy_profile_path or (D/'free_score_diagnostic/free_policy_profile.json' if zero_prediction_cost else R/'gpu_candidate_no_gate_profile.json'))
    gp=Path(gpu_profile_path or (D/'free_score_diagnostic/free_gpu_profile.json' if zero_prediction_cost else D/'shared_gpu_final_profile.json'))
    p=profile(str(pp));g=profile(str(gp))
    scores=[E.query_scores(flat,i) for i in range(len(queries))] if s['method']=='pq8t' else None
    upper_stages=0;prefixes=[0]*len(queries)
    if include_upper:
        upper=json.loads((D/'upper_work_counts.json').read_text())['splits'][split]['rows'][:len(queries)]
        expanded=[]
        for i,(source,u) in enumerate(zip(queries,upper)):
            assert source['query_id']==u['query_id']
            assert source['parents'][1]==u['final_entry'] and source['demands'][0]==[] and source['compute_counts'][0]==1
            counts=list(u['distance_counts']);n=len(counts);prefixes[i]=n;q=dict(source)
            for key in ['demands','predictions','queue','queue_scores','frontier_nodes','frontier_predictions','_gated_exact']:
                if key in q:q[key]=[[] for _ in counts]+source[key]
            q['parents']=[-1 for _ in counts]+source['parents']
            q['compute_counts']=counts+[0]+source['compute_counts'][1:]
            if scores is not None:scores[i]=[(np.empty(0,np.float32),np.empty(0,np.float32)) for _ in counts]+scores[i]
            expanded.append(q);upper_stages+=n
        queries=expanded
    work=[dict(demands=[[v for v in w if not pins[vp[v]]] for w in q['demands']],compute_counts=q['compute_counts'],frontier_nodes=q['frontier_nodes'],query_id=q['query_id']) for q in queries]
    catalogs=[[list(dict.fromkeys(int(vp[v]) for v in wave if not pins[vp[v]])) for wave in q['demands']] for q in queries]
    last_uses=[{page:wi for wi,wave in enumerate(cat) for page in wave} for cat in catalogs]
    policies=[]
    if oracle_mode=='no_hbf':
        for q in work:q['demands']=[[] for _ in q['demands']]
    def factory(q,qi,rid):
        obj=E.CausalPolicy(queries[qi],vp,pins,s,p,None if scores is None else scores[qi]);obj.page_bank=banks
        if oracle_mode=='proposal':obj=ProposalTimingPolicy(obj,catalogs[qi],lookahead)
        elif oracle_mode=='owner_filter':obj=OwnerFutureFilter(obj,last_uses[qi])
        elif oracle_mode in ('future','no_hbf'):
            obj=FuturePolicy(catalogs[qi],lookahead,(prefixes[qi] if oracle_start=='l0_only' else 0),enabled=oracle_mode=='future',future_floor=(next((i for i in range(prefixes[qi]+1,len(catalogs[qi])) if catalogs[qi][i]),len(catalogs[qi])) if oracle_start=='admission' else 0))
        if instant_prediction:obj=InstantPrediction(obj)
        policies.append(obj)
        return obj
    stream=make_stream([q['query_id'] for q in queries],rate,seed,warmup_cycles,measure_cycles,split=split)
    if closed_loop:
        for r in stream['records']:r['arrival_us']=0.
        stream['metadata']['closed_loop']=True
    cfg=dict(host_cache_pages=plan['lru_pages'],max_active=max_active,global_spec_window=global_spec_window,
             per_query_spec_window=s['budget'],exact_cost_by_count=g.get('persistent_exact_cost_by_count',p['common_exact']['warm_by_count_us']),
             gpu_mode=gpu_mode,gpu_max_batch=32 if gpu_mode=='dispatch_microbatch_max32' else 1)
    supported={x.name for x in fields(Config)}
    if 'measurement_start_us' in supported and not closed_loop:
        cfg.update(measurement_start_us=stream['metadata']['measurement_start_us'],measurement_end_us=stream['metadata']['measurement_end_us'])
    if config_overrides:cfg.update(config_overrides)
    result=run_stream(work,stream['records'],vp,banks,Config(**cfg),factory,g)
    metrics=closed_loop_metrics(result,stream['metadata']['warmup_requests']) if closed_loop else stream_metrics(result,stream['metadata'],bootstrap_reps=bootstrap_reps)
    if not closed_loop:
        metrics['measurement_completed_throughput_qps']=metrics['completed_qps']
        metrics['nonstationary']=metrics['stability_classification']=='overload_evidence'
    return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,
        proposal_timing_stats={k:sum(getattr(x,'proposal_stats',{}).get(k,0) for x in policies) for k in ['waves','raw_pre','raw_post','raw_union','never_removed','beyond_horizon_removed','selected']},
        oracle_metadata=dict(mode=oracle_mode,reclaim_codes=reclaim_codes,zero_prediction_cost=zero_prediction_cost,lookahead=lookahead,oracle_start=oracle_start,instant_prediction=instant_prediction,
          prediction_timing='no GPU prediction tasks; immediate decision at wave entry' if instant_prediction else 'zero execution duration can retain score queue/barrier when approximate-score counters increase',
          lookahead_scope='L0 parent waves; admission mode targets from first nonempty pin-filtered L0 demand wave for lookahead waves immediately at admission during upper navigation; it knows the eventual upper endpoint and future L0 targets, then rolls with current L0 wave; l0_only starts at initial L0 placeholder',
          proposal_scope='proposal mode only: form current-state base PQ preissue union prepare at wave entry; require idle=False; remove owner-never-future and beyond horizon pages; stable earliest-next-use ordering; issue once; selected subset checked every wave; no new page identity; cross-wave cache/readygate feedback retained',
          target_scope='owner_filter removes owner-futureless proposals but can remove cross-query reuse; future supplies exact future targets including missed proposals, not a pure timing intervention',
          feedback_scope='cache changes retain ready-gate and resulting target feedback; horizon changes both lookahead and working set; factorial differences are not additive causal components',
          removed_owner_futureless_candidates=sum(getattr(x,'removed',0) for x in policies),
          filter_scope='owner future demands only; may exclude cross-query useful opportunities; not perfect global-use filtering',
          memory_scope='ordinary ledger deletes code/assets/PQscratch, oracle provides zero-storage prediction information' if reclaim_codes else 'PQ code/assets/scratch retained when spec method is pq8t',
          bound_status='same-scheduler relaxed replay; no-HBF model relaxes physical capacity and no greedy replay is a certified optimum'),
        policy_profile_path=str(pp),policy_profile_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        gpu_profile_path=str(gp),gpu_profile_sha256=hashlib.sha256(gp.read_bytes()).hexdigest(),
        source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path(__file__),Path(E.__file__),R/'concurrent_analysis/shared_simulator.py',R/'shared_load_ledger.py']},
        stream_metadata=stream['metadata'],include_upper=include_upper,upper_distance_stages_in_query_catalog=upper_stages,metrics=metrics,result=result,wall_seconds=time.perf_counter()-started)


class OwnerFutureFilter:
    """Only delete proposed pages whose owner has no strictly later demand."""
    def __init__(self,base,last_uses):self.base=base;self.last_uses=last_uses;self.removed=0
    def __getattr__(self,name):return getattr(self.base,name)
    def filter(self,pages,wi):
        out=[p for p in pages if self.last_uses.get(p,-1)>wi]
        self.removed+=len(pages)-len(out);return out
    def preissue(self,wi,state):return self.filter(self.base.preissue(wi,state),wi)
    def prepare(self,wi,pages,groups,state):
        targets,cost=self.base.prepare(wi,pages,groups,state)
        return self.filter(targets,wi),cost

class FuturePolicy:
    """Future exact demand pages ordered by earliest use; physical limits unchanged."""
    def __init__(self,catalog,lookahead,start_wave,enabled=True,future_floor=0):
        self.catalog=catalog;self.lookahead=lookahead;self.start_wave=start_wave;self.enabled=enabled;self.future_floor=future_floor
    def preissue(self,wi,state):
        if not self.enabled or wi<self.start_wave:return []
        begin=max(wi+1,self.future_floor)
        return list(dict.fromkeys(p for wave in self.catalog[begin:begin+self.lookahead] for p in wave))
    def prepare(self,*args):return [],0.


class InstantPrediction:
    """Free information is ready immediately, not a zero-duration GPU queue job."""
    approx_scored_vectors=0
    prep_charged_us=0.
    exact_scored_this_wave=0
    def __init__(self,base):self.base=base
    def __getattr__(self,name):return getattr(self.base,name)
    def preissue(self,wi,state):return self.base.preissue(wi,state)
    def prepare(self,wi,pages,groups,state):
        targets,_=self.base.prepare(wi,pages,groups,state)
        return targets,0.

class ProposalTimingPolicy:
    """Keep only current PQ proposals; clairvoyantly filter and order their use times."""
    approx_scored_vectors=0
    prep_charged_us=0.
    exact_scored_this_wave=0
    def __init__(self,base,catalog,horizon):
        self.base=base;self.catalog=catalog;self.horizon=horizon;self.positions={};self.proposal_stats={}
        for wi,wave in enumerate(catalog):
            for page in wave:self.positions.setdefault(page,[]).append(wi)
    def __getattr__(self,name):return getattr(self.base,name)
    def add(self,key,n):self.proposal_stats[key]=self.proposal_stats.get(key,0)+n
    def preissue(self,wi,state):
        # With idle=False the base target selection only inspects unchanged host
        # state; moving prepare before physical preissue adds no target information.
        pre=list(self.base.preissue(wi,state))
        post,_=self.base.prepare(wi,self.catalog[wi],[],state)
        post=list(post);raw=list(dict.fromkeys(pre+post));ranked=[];never=0;beyond=0
        for rank,page in enumerate(raw):
            positions=self.positions.get(page,[]);i=bisect.bisect_right(positions,wi)
            if i==len(positions):never+=1;continue
            nxt=positions[i]
            if nxt-wi>self.horizon:beyond+=1;continue
            ranked.append((nxt,rank,page))
        ranked.sort()
        selected=[page for _,_,page in ranked]
        assert set(selected)<=set(raw),'oracle added a non-PQ target'
        assert len(selected)==len(set(selected))
        assert len(selected)+never+beyond==len(raw)
        self.add('waves',1);self.add('raw_pre',len(pre));self.add('raw_post',len(post))
        self.add('raw_union',len(raw));self.add('never_removed',never)
        self.add('beyond_horizon_removed',beyond);self.add('selected',len(selected))
        return selected
    def prepare(self,*args):return [],0.
