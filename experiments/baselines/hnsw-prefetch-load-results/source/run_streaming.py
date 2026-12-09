"""Independent zero-score-cost completion-streaming diagnostic, fixed semantics."""
from pathlib import Path
import json,time,hashlib,itertools
import numpy as np
from experiment import load,maps,R
from budget import ledger,cache_plan,pinned_mask
from streaming_simulator import Config,replay_query,summarize
from streaming_policy import StreamingExactPolicy

class StageOnly:
    def __init__(self,inner):self.inner=inner
    def prepare(self,*args):return self.inner.prepare(*args)

def evaluate(queries,layout,spec,stream=True):
    vp,banks=maps(layout);account=ledger(spec['pool_mib'],{'ranking_scratch_bytes':1024});plan=cache_plan(account,spec['pin_fraction'])
    pins=pinned_mask(np.load(R/f'{layout}_train_hot_order.npy'),plan['pinned_pages']);rows=[];counts=[]
    cfg=Config(host_cache_pages=plan['lru_pages'])
    for q in queries:
        inner=StreamingExactPolicy(q,vp,pins,queue_k=8,new_k=1);policy=inner if stream else StageOnly(inner)
        work={'demands':[[v for v in w if not pins[vp[v]]] for w in q['demands']],'predictions':[[] for _ in q['demands']]}
        row=replay_query(work,vp,banks,cfg,policy=policy,budget=spec['budget'])
        row.update(exact_vectors=inner.exact_vectors,start_exact_vectors=inner.start_exact_vectors,completion_exact_vectors=inner.completion_exact_vectors,graph_metadata_bytes=inner.graph_metadata_bytes)
        rows.append(row)
        counts.append(inner.exact_done_by_wave)
    return {'spec':spec,'streaming':stream,'ledger':account,'cache_plan':plan,'summary':summarize(rows),'rows':rows,'exact_counts_by_query_wave':counts}

def save(name,x):(R/name).write_text(json.dumps(x,indent=2))
if __name__=='__main__':
    queries=load('validation',32);results={};selections={}
    if (R/'streaming_validation.json').exists():
        try:results=json.loads((R/'streaming_validation.json').read_text())
        except json.JSONDecodeError:results=json.loads((R/'streaming_validation_backup.json').read_text())
    for layout in ['gorder','porder']:
        results.setdefault(layout,{});selections[layout]={}
        for pool in [8,16,32]:
            choices=[]
            for pin,budget in itertools.product([0.,.5,.9],[32,64,128]):
                spec=dict(pool_mib=pool,pin_fraction=pin,budget=budget);key=f'pool{pool}_pin{pin}_budget{budget}'
                value=results[layout].get(key)
                if value is None:value=evaluate(queries,layout,spec)
                results[layout][key]=value;choices.append(value)
                print('VALIDATION',layout,key,value['summary']['time_us'],flush=True);save('streaming_validation.json',results)
            best=min(choices,key=lambda x:x['summary']['time_us']);selections[layout][str(pool)]=best['spec']
    frozen={'selections':selections,'selection':'validation first32 only; same ordinary top8 plus completion-driven exact bestfrontier lookahead',
        'assumptions':'zero exact-score and graph/controller cost; diagnostic optimistic model, not measured E2E or optimal bound',
        'memory':'no PQ; rawcache allocation charged same incremental pool; 1KiB score/ranking scratch',
        'fresh_scope':'first256 fresh queries, not used for parameter selection',
        'source_sha256':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['streaming_simulator.py','streaming_policy.py','run_streaming.py']}}
    save('streaming_frozen_selection.json',frozen)
    print('Streaming frozen; waiting root frozen_selection.json before fresh access',flush=True)
    while not (R/'frozen_selection.json').exists():time.sleep(2)
    queries=load('fresh',256);out={}
    for layout,choices in selections.items():
        out[layout]={}
        for pool,spec in choices.items():
            stream=evaluate(queries,layout,spec,True);stage=evaluate(queries,layout,spec,False)
            out[layout][pool]={'stream':stream,'same_config_stage_zero':stage}
            print('FRESH',layout,pool,stream['summary']['time_us'],stage['summary']['time_us'],flush=True)
            save('streaming_fresh.json',out)
