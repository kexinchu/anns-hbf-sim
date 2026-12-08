"""Assumed compute/control costs, NOT device end-to-end measurements."""
from dataclasses import replace
import json
from run_causal import R,load,layouts,evaluate,save
from simulator import Config

if __name__=='__main__':
    frozen=json.loads((R/'causal_frozen_selection.json').read_text())
    queries=load('holdout')[:256];p,b=layouts()['gorder'];out={}
    specs={'none':dict(policy='none',budget=0),**frozen['specifications']['gorder']}
    configs={'base':Config(),**{f'control_{us}us':replace(Config(),policy_overhead_us=us) for us in [.05,.2,1.]},
             **{f'compute_{us}us_per_vector':replace(Config(),compute_us_per_vector=us) for us in [.005,.02]}}
    for label,cfg in configs.items():
        out[label]={}
        for name,spec in specs.items():
            out[label][name]=evaluate(queries,p,b,spec,cfg)
            print(label,name,out[label][name]['summary']['time_us'],flush=True)
        save('compute_sensitivity.json',{'scope':'first256 untouched holdout queries, frozen policies, hypothetical costs','configurations':out})
