"""Validation-frozen two-hop oracle under full and predictor-conditional budgets.

Usage: python run_oracle_controls.py --selection frozen_selection.json
All storage actions are charged. Oracle address selection/scoring is idealized
zero cost; it does not inherit measured PQ preparation or per-wave score cost.
"""
import argparse,gzip,json,sys,socket,hashlib,multiprocessing as mp
HOST=socket.gethostname().lower()
if not (HOST.startswith("cloudsys") or HOST.split(".")[0]=="kexin-server"):raise SystemExit("remote-only experiment host required")
from pathlib import Path
import numpy as np
from remote_oracle_simulator import Config,replay_query,summarize
from remote_experiment import UPPER
from budget import ROOT,ledger,cache_plan,fit_hot_order,pinned_mask,filter_pinned
sys.path.insert(0,str(ROOT.parent/'hnsw-prefetch'))
from oracle_policies import make_future_policy,relaxed_cold_lower_bound

def load(split):
    with gzip.open(ROOT/f'{split}_causal.json.gz','rt') as f:return json.load(f)

def maps():
    old=ROOT.parent/'hnsw-layout-generalization';d=ROOT.parent/'hnsw-layout-diagnosis'
    return {'gorder':(np.load(d/'objective_long_0.npy'),np.load(d/'objective_long_0_banks.npy')),
            'porder':(np.load(old/'layouts/porder4096_strict.npy')//8,np.load(old/'layouts/porder4096_strict_banks.npy'))}

def prepare(qs,vp,mask):
    out=[]
    for source in qs:
        q=filter_pinned(source,vp,mask)
        q['predictions']=[a+b for a,b in zip(q['predictions'],q['frontier_predictions'])]
        q.pop('preparation_us',None);q.pop('policy_us_by_wave',None);q.pop('policy_overhead_us_by_wave',None)
        out.append(q)
    return out

def perfect_next_parent_policy(query,vector_page,queue_k=8):
    """Diagnostic oracle knows only the next actual parent, then ordinary queue.

    Does not filter ordinary candidates using deeper future page relevance.
    Unlike prepare(), pass a filtered query retaining separate queue/frontier
    prediction lists so parent-to-neighbor alignment remains explicit.
    """
    def policy(wi,pages,groups,state):
        if wi+1>=len(query['parents']):return []
        target=query['parents'][wi+1];extra=[]
        if target in query['frontier_nodes'][wi]:
            i=query['frontier_nodes'][wi].index(target)
            extra=query['frontier_predictions'][wi][i]
        elif target in query['queue'][wi]:
            i=query['queue'][wi].index(target);extra=query['predictions'][wi][i]
        # At initialization the candidate graph snapshot can intentionally be
        # empty. Do not invent addresses if target has not been exposed.
        result=[int(vector_page[v]) for v in extra]
        result.extend(p for g in groups[:queue_k] for p in g)
        return list(dict.fromkeys(result))
    return policy

class EarlyOracle:
    def __init__(self,q,vp,pins,ec,base):self.q=q;self.vp=vp;self.pins=pins;self.ec=ec;self.base=base
    def prepare(self,wi,pages,groups,state):
        self.exact_scored_this_wave=sum(bool(UPPER[v] or self.pins[self.vp[v]] or int(self.vp[v]) in state['host']) for v in self.q['frontier_nodes'][wi])
        n=self.exact_scored_this_wave
        self.post_issue_compute_us=(self.ec['warm_intercept_us']+n*self.ec['warm_per_vector_us']) if n else 0.
        return self.base(wi,pages,groups,state),0.

_CTX=None
WORKERS=4
def one_oracle(q):
    vp,pb,cfg,horizon,window,ec,kind,pins=_CTX
    base=perfect_next_parent_policy(q,vp) if kind=='parent' else make_future_policy(q,vp,horizon,True)
    policy=EarlyOracle(q,vp,pins,ec,base) if pins is not None else base
    return replay_query(q,vp,pb,cfg,policy=policy,budget=window)
def run(qs,vp,pb,plan,horizon,window,ec,kind='future',pins=None):
    global _CTX
    cfg=Config(host_cache_pages=int(plan['lru_pages']),exact_intercept_us=ec['warm_intercept_us'],exact_per_vector_us=ec['warm_per_vector_us'],exact_cost_by_count=ec.get('common_by_count_us'))
    _CTX=(vp,pb,cfg,horizon,window,ec,kind,pins)
    with mp.get_context('fork').Pool(WORKERS) as pool:rows=pool.map(one_oracle,qs,chunksize=4)
    return {'summary':summarize(rows),'rows':rows,
            'cold_remaining_work_lower_bounds':[relaxed_cold_lower_bound(q,vp,pb,cfg) for q in qs]}

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--selection',default='remote_frozen_selection.json');arg.add_argument('--screen',type=int,default=32)
    arg.add_argument('--output-prefix',default='remote_oracle_budget');arg.add_argument('--validation-only',action='store_true')
    arg.add_argument('--profile',default='gpu_profile_frozen.json')
    args=arg.parse_args();path=Path(args.selection)
    profile_path=Path(args.profile);profile_path=profile_path if profile_path.is_absolute() else ROOT/profile_path
    profile=json.loads(profile_path.read_text());ec=dict(profile['exact_cache']);ec['common_by_count_us']=profile['common_exact']['warm_by_count_us']
    assert any(x in json.dumps(profile).lower() for x in ('gpu','cuda','a6000')), 'remote GPU profile required'
    if not path.is_absolute():path=ROOT/path
    frozen=json.loads(path.read_text());selections=frozen.get('selections',frozen)
    validation=load('validation')[:args.screen];physical=maps();choices={};screen={}
    for layout,pools in selections.items():
        if layout not in physical:continue
        vp,pb=physical[layout];order=fit_hot_order(layout,vp)
        choices[layout]={};screen[layout]={}
        for pool,families in pools.items():
            total_mib=float(pool);choices[layout][pool]={};screen[layout][pool]={}
            # Full-pool oracle may select a train-hot pin fraction on validation;
            # conditional references keep each predictor's selected pin fraction.
            plans={'full_pool':[(ledger(total_mib,{"ranking_scratch_bytes":1024}),f) for f in [0.,.5,.9]],'perfect_nextparent':[(ledger(total_mib,{"ranking_scratch_bytes":1024}),f) for f in [0.,.5,.9]]}
            for family,entry in families.items():
                if family in ('pq','pca') and entry is not None:
                    plans['conditional_'+family]=[(entry['ledger'],float(entry['pin_fraction']))]
            for label,candidates in plans.items():
                screen[layout][pool][label]=[];best=None
                for led,pin in candidates:
                    plan=cache_plan(led,pin);mask=pinned_mask(order,plan['pinned_pages'])
                    kind='parent' if label=='perfect_nextparent' else 'future'
                    qs=[filter_pinned(q,vp,mask) for q in validation] if kind=='parent' else prepare(validation,vp,mask)
                    for horizon in ([None] if kind=='parent' else [4,None]):
                        for window in [32,64,128]:
                            for early in [False,True]:
                                result=run(qs,vp,pb,plan,horizon,window,ec,kind,mask if early else None)
                                rec={'early_exact':early,'kind':kind,'initialization_bytes':led['code_bytes']+led['asset_bytes']+plan['pinned_prefill_bytes'],'ledger':led,'cache_plan':plan,'pin_fraction':pin,'horizon':horizon,'budget':window,
                                     'validation_queries':len(validation),'validation_us':result['summary']['time_us']}
                                screen[layout][pool][label].append(rec)
                                if best is None or rec['validation_us']<best['validation_us']:best=rec
                                print('VAL',layout,pool,label,pin,horizon,window,rec['validation_us'],flush=True)
                choices[layout][pool][label]=best
                (ROOT/f'{args.output_prefix}_validation.json').write_text(json.dumps(screen,indent=2))
    (ROOT/f'{args.output_prefix}_frozen.json').write_text(json.dumps({'selections':choices,'source_selection':str(path),
        'oracle_knowledge':'future demand only among current queue and frontier neighbor addresses',
        'control_cost':'idealized zero address-selection/scoring cost',
        'not_optimum_proof':True,'host':HOST,'profile_sha256':hashlib.sha256(profile_path.read_bytes()).hexdigest(),'full_distance_cost':True,'compute_scope':'future selection issues first at zero cost; exact computation on frontier resident at wave entry overlaps I/O and is credited at barrier; remaining common exact work paid' },indent=2))
    if args.validation_only:sys.exit(0)
    # Fresh query file first opened after all choices above are persisted.
    test=load('fresh');out={}
    for layout,pools in choices.items():
        vp,pb=physical[layout];order=fit_hot_order(layout,vp);out[layout]={}
        for pool,refs in pools.items():
            out[layout][pool]={}
            for label,rec in refs.items():
                mask=pinned_mask(order,rec['cache_plan']['pinned_pages'])
                qs=[filter_pinned(q,vp,mask) for q in test] if rec['kind']=='parent' else prepare(test,vp,mask)
                result=run(qs,vp,pb,rec['cache_plan'],rec['horizon'],rec['budget'],ec,rec['kind'],mask if rec['early_exact'] else None);result['selection']=rec
                out[layout][pool][label]=result
                print('FRESH',layout,pool,label,result['summary']['time_us'],flush=True)
                (ROOT/f'{args.output_prefix}_fresh.json').write_text(json.dumps(out,indent=2))
