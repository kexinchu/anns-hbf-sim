"""Validation-selected causal policies, then one untouched holdout evaluation."""
from pathlib import Path
import gzip,json,hashlib,time
import numpy as np
from simulator import Config,replay_query,summarize

R=Path(__file__).resolve().parent
S=R.parent/'hnsw-layout-generalization';D=R.parent/'hnsw-layout-diagnosis'

def layouts():
    return {'gorder':(np.load(D/'objective_long_0.npy'),np.load(D/'objective_long_0_banks.npy')),
            'porder':(np.load(S/'layouts/porder4096_strict.npy')//8,np.load(S/'layouts/porder4096_strict_banks.npy'))}

def load(split):
    with gzip.open(R/f'{split}_causal.json.gz','rt') as f:rows=json.load(f)
    supplement=R/f'{split}_frontier.json.gz'
    if supplement.exists():
        with gzip.open(supplement,'rt') as f:extra=json.load(f)
        assert len(rows)==len(extra)
        for q,e in zip(rows,extra):
            assert q['query_id']==e['query_id'];q.update(e)
    return rows

def evaluate(q,p,b,spec,cfg=Config()):
    rows=[replay_query(x,p,b,config=cfg,**spec) for x in q]
    return {'spec':spec,'summary':summarize(rows),'per_query':rows}

def save(name,data):
    (R/name).write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    validation=load('validation');maps=layouts();results={};selected={}
    old=json.loads((R/'causal_validation.json').read_text()) if (R/'causal_validation.json').exists() else {}
    specs=[{'policy':'none','budget':0}]
    for policy in ['ordinary','idle','phase']:
        for k in [1,4,8]:
            for budget in [8,32,64,128]:
                specs.append(dict(policy=policy,candidate_k=k,budget=budget))
    for policy in ['rank','adaptive']:
        for budget in [8,32,64,128]:specs.append(dict(policy=policy,budget=budget))
    # Two-hop graph policies added only if their trace field and API are ready.
    if 'frontier_predictions' in validation[0]:
        for weight in [.05,.25,1.]:
            for budget in [32,64,128]:
                specs.append(dict(policy='graph',budget=budget,frontier_weight=weight))
    for layout,(p,b) in maps.items():
        results[layout]={}
        for i,spec in enumerate(specs):
            key='_'.join(f'{k}={v}' for k,v in spec.items())
            result=old.get(layout,{}).get(key)
            if result is None:result=evaluate(validation[:64],p,b,spec)
            results[layout][key]=result
            print(layout,key,result['summary']['time_us'],flush=True)
            save('causal_validation.json',results)
        # Uniform first64 validation screen, followed by full256 reranking.
        # No holdout queries participate in either stage.
        finalists=[]
        for family in [('ordinary','idle','phase'),('rank','adaptive','graph')]:
            eligible=[k for k,v in results[layout].items() if v['spec']['policy'] in family]
            finalists+=sorted(eligible,key=lambda k:np.mean([r['time_us'] for r in results[layout][k]['per_query'][:64]]))[:4]
        for key in finalists:
            if len(results[layout][key]['per_query'])<256:
                results[layout][key]=evaluate(validation,p,b,results[layout][key]['spec'])
                print('FULL_VALIDATION',layout,key,results[layout][key]['summary']['time_us'],flush=True)
        save('causal_validation.json',results)
        ordinary={k:v for k,v in results[layout].items() if k in finalists and v['spec']['policy'] in ['ordinary','idle','phase']}
        proposed={k:v for k,v in results[layout].items() if k in finalists and v['spec']['policy'] in ['rank','adaptive','graph']}
        selected[layout]={'ordinary':min(ordinary,key=lambda k:ordinary[k]['summary']['time_us']),
                          'proposed':min(proposed,key=lambda k:proposed[k]['summary']['time_us'])}
    freeze={'selection':selected,'selection_split':'validation256','test_split':'holdout1024',
            'screening':'first64 validation queries for all configs; top4 each family reranked on full256',
            'simulator_sha256':hashlib.sha256((R/'simulator.py').read_bytes()).hexdigest(),
            'config':Config().__dict__,'no_test_tuning':True,
            'specifications':{l:{family:results[l][key]['spec'] for family,key in choices.items()} for l,choices in selected.items()}}
    save('causal_frozen_selection.json',freeze)
    test=load('holdout');out={}
    for layout,(p,b) in maps.items():
        out[layout]={'none':evaluate(test,p,b,dict(policy='none',budget=0))}
        for family,spec in freeze['specifications'][layout].items():
            out[layout][family]=evaluate(test,p,b,spec)
            print('HOLDOUT',layout,family,out[layout][family]['summary']['time_us'],flush=True)
        save('causal_holdout.json',out)
