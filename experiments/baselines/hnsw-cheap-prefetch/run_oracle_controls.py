"""Validation-frozen two-hop oracle under full and predictor-conditional budgets.

Usage: python run_oracle_controls.py --selection frozen_selection.json
All storage actions are charged. Oracle address selection/scoring is idealized
zero cost; it does not inherit measured PQ preparation or per-wave score cost.
"""
import argparse,gzip,json,sys
from pathlib import Path
import numpy as np
from simulator import Config,replay_query,summarize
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

def run(qs,vp,pb,plan,horizon,window):
    cfg=Config(host_cache_pages=int(plan['lru_pages']))
    rows=[replay_query(q,vp,pb,cfg,policy=make_future_policy(q,vp,horizon,True),budget=window) for q in qs]
    return {'summary':summarize(rows),'rows':rows,
            'cold_remaining_work_lower_bounds':[relaxed_cold_lower_bound(q,vp,pb,cfg) for q in qs]}

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--selection',default='frozen_selection.json');arg.add_argument('--screen',type=int,default=32)
    arg.add_argument('--output-prefix',default='oracle_budget');arg.add_argument('--validation-only',action='store_true')
    args=arg.parse_args();path=Path(args.selection)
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
            plans={'full_pool':[(ledger(total_mib),f) for f in [0.,.5,.9]]}
            for family,entry in families.items():
                if family in ('pq','pca') and entry is not None:
                    plans['conditional_'+family]=[(entry['ledger'],float(entry['pin_fraction']))]
            for label,candidates in plans.items():
                screen[layout][pool][label]=[];best=None
                for led,pin in candidates:
                    plan=cache_plan(led,pin);qs=prepare(validation,vp,pinned_mask(order,plan['pinned_pages']))
                    for horizon in [4,None]:
                        for window in [32,64,128]:
                            result=run(qs,vp,pb,plan,horizon,window)
                            rec={'ledger':led,'cache_plan':plan,'pin_fraction':pin,'horizon':horizon,'budget':window,
                                 'validation_queries':len(validation),'validation_us':result['summary']['time_us']}
                            screen[layout][pool][label].append(rec)
                            if best is None or rec['validation_us']<best['validation_us']:best=rec
                            print('VAL',layout,pool,label,pin,horizon,window,rec['validation_us'],flush=True)
                choices[layout][pool][label]=best
                (ROOT/f'{args.output_prefix}_validation.json').write_text(json.dumps(screen,indent=2))
    (ROOT/f'{args.output_prefix}_frozen.json').write_text(json.dumps({'selections':choices,'source_selection':str(path),
        'oracle_knowledge':'future demand only among current queue and frontier neighbor addresses',
        'control_cost':'idealized zero address-selection/scoring cost',
        'not_optimum_proof':True},indent=2))
    if args.validation_only:sys.exit(0)
    # Fresh query file first opened after all choices above are persisted.
    test=load('fresh');out={}
    for layout,pools in choices.items():
        vp,pb=physical[layout];order=fit_hot_order(layout,vp);out[layout]={}
        for pool,refs in pools.items():
            out[layout][pool]={}
            for label,rec in refs.items():
                qs=prepare(test,vp,pinned_mask(order,rec['cache_plan']['pinned_pages']))
                result=run(qs,vp,pb,rec['cache_plan'],rec['horizon'],rec['budget']);result['selection']=rec
                out[layout][pool][label]=result
                print('FRESH',layout,pool,label,result['summary']['time_us'],flush=True)
                (ROOT/f'{args.output_prefix}_fresh.json').write_text(json.dumps(out,indent=2))
