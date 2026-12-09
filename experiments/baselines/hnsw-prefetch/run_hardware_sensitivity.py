"""Fixed validation-selected policies; sensitivity only, no retuning on test."""
from dataclasses import replace
import json
from run_causal import R,load,layouts,evaluate,save
from simulator import Config

def main():
    freeze=json.loads((R/'causal_frozen_selection.json').read_text())
    test=load('holdout')[:256]
    configs={'default':Config(), 'host0':Config(host_cache_pages=0), 'host32':Config(host_cache_pages=32),
             'slots1':Config(slots=1),'slots4':Config(slots=4),
             'sense1':Config(sense_us=1.),'sense12':Config(sense_us=12.)}
    output={'scope':'holdout first256 fixed subset, sensitivity only, policies frozen on validation',
            'query_ids':[q['query_id'] for q in test],'results':{}}
    for layout,(p,b) in layouts().items():
        output['results'][layout]={}
        specs={'none':dict(policy='none',budget=0),**freeze['specifications'][layout]}
        for name,cfg in configs.items():
            output['results'][layout][name]={'config':cfg.__dict__,'policies':{}}
            for family,spec in specs.items():
                result=evaluate(test,p,b,spec,cfg)
                output['results'][layout][name]['policies'][family]=result
                print(layout,name,family,result['summary']['time_us'],flush=True)
                save('hardware_sensitivity.json',output)
if __name__=='__main__':main()
