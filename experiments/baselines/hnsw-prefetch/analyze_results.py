"""Paired held-out analysis; rerun after causal/oracle jobs finish."""
from pathlib import Path
import json
import numpy as np
R=Path(__file__).resolve().parent

def paired(a,b):
    a=np.array([x['time_us'] for x in a]);b=np.array([x['time_us'] for x in b]);d=a-b
    rng=np.random.default_rng(20261116);indices=rng.integers(len(d),size=(5000,len(d)))
    return {'saved_us':float(d.mean()),'saved_fraction':float(d.mean()/a.mean()),
            'paired_bootstrap95_us':np.quantile(d[indices].mean(axis=1),[.025,.975]).tolist(),
            'queries_faster':int((d>1e-8).sum()),'queries_slower':int((d<-1e-8).sum())}

if __name__=='__main__':
    causal=json.loads((R/'causal_holdout.json').read_text());result={}
    oracle=json.loads((R/'oracle_holdout.json').read_text())
    twohop=json.loads((R/'oracle_twohop_holdout.json').read_text())
    ordinary64=json.loads((R/'ordinary64_holdout.json').read_text())['results']
    for layout,methods in causal.items():
        result[layout]={'summary':{k:v['summary'] for k,v in methods.items()},
            'ordinary_vs_none':paired(methods['none']['per_query'],methods['ordinary']['per_query']),
            'proposed_vs_none':paired(methods['none']['per_query'],methods['proposed']['per_query']),
            'proposed_vs_ordinary':paired(methods['ordinary']['per_query'],methods['proposed']['per_query'])}
        for method in ['ordinary','proposed']:
            s=methods[method]['summary'];base=methods['none']['summary']
            lower=np.mean([x['lower_bound_us'] for x in oracle[layout]['lower_bound']])
            witness=oracle[layout]['fullfuture']['summary']['time_us']
            saved=base['time_us']-s['time_us']
            result[layout][method+'_resource_ratios']={
                'sense_amplification':s['senses']/base['senses'],
                'output_amplification':s['output_bytes']/base['output_bytes'],
                'unused_prefetch_fraction':s['wrong_prefetch']/s['prefetch_issued'],
                'serialized_added_cost_break_even_us_per_wave':saved/s['waves'],
                'oracle_capture_interval':[saved/(base['time_us']-lower),min(1.,saved/(base['time_us']-witness))]}
        result[layout]['oracle']={
            'fullfuture':oracle[layout]['fullfuture']['summary'],
            'queue_visible':oracle[layout]['candidate']['summary'],
            'twohop_visible':twohop[layout]['twohop_candidate']['summary'],
            'lower_bound_mean_us':float(lower)}
        result[layout]['ordinary64_summary']=ordinary64[layout]['summary']
        result[layout]['proposed_vs_ordinary64']=paired(ordinary64[layout]['per_query'],methods['proposed']['per_query'])
    (R/'analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:{x:y for x,y in v.items() if x!='summary'} for k,v in result.items()},indent=2))
