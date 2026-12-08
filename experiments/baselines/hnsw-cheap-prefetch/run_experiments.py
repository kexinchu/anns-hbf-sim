"""Staged validation tuning, frozen before fresh-query latency evaluation."""
import json,hashlib,multiprocessing as mp,itertools
from functools import lru_cache
from experiment import *
DATA=None;PROFILE=None;SPLIT='validation'
@lru_cache(None)
def scores(method):return load_scores(SPLIT,method)
def task(job):
    layout,spec,count=job
    flat=scores(spec['method']) if spec['method'] not in ('ordinary','cached_exact') else None
    return layout,spec,evaluate(DATA[:count],SPLIT,layout,spec,PROFILE,flat)
def key(spec):return json.dumps(spec,sort_keys=True)
def save(name,obj):(R/name).write_text(json.dumps(obj,indent=2))
def batch(jobs,output,filename,workers=3):
    jobs=[j for j in jobs if key(j[1]) not in output.get(j[0],{}) or len(output[j[0]][key(j[1])]['rows'])<j[2]]
    with mp.get_context('fork').Pool(workers) as pool:
        for layout,spec,result in pool.imap_unordered(task,jobs):
            output.setdefault(layout,{})[key(spec)]=result
            print(layout,spec,result['summary']['time_us'],flush=True)
            save(filename,output)
def family(s):
    m=s['method'];return m if m in ('ordinary','cached_exact') else ('pq' if m.startswith('pq') else 'pca')
def rank(results,pool,fam,count):
    eligible=[r for r in results.values() if r['spec']['pool_mib']==pool and family(r['spec'])==fam]
    return sorted(eligible,key=lambda r:np.mean([x['time_us'] for x in r['rows'][:count]]))

if __name__=='__main__':
    PROFILE=json.loads((R/'cost_profile_frozen.json').read_text());DATA=load('validation')
    meta=json.loads((R/'code_metadata.json').read_text())['methods']
    gates=json.loads((R/'gate_validation_diagnosis.json').read_text())
    pools=[8,16,32];families=['ordinary','cached_exact','pq','pca'];screen={};jobs=[]
    if (R/'validation_screen.json').exists():
        try:screen=json.loads((R/'validation_screen.json').read_text())
        except json.JSONDecodeError:screen=json.loads((R/'validation_screen_backup.json').read_text())
    for pool in pools:
        common=dict(pool_mib=pool,timing_kind='score_only',mode='hybrid')
        for method in ['ordinary','cached_exact']:
            for pin,k,b in itertools.product([0.,.5,.9],[4,8],[32,64,128]):
                jobs.append(('gorder',dict(common,method=method,pin_fraction=pin,queue_k=k,budget=b,new_k=1),32))
        for method in meta:
            if not ledger(pool,meta[method])['feasible']:continue
            bestgates=sorted(gates[method]['gates'],key=lambda g:-gates[method]['gates'][g]['accuracy'])[:2]
            for gate,n,cached in itertools.product(bestgates,[1,2],[False,True]):
                jobs.append(('gorder',dict(common,method=method,pin_fraction=.5,queue_k=8,budget=64,new_k=n,gate=float(gate),combine_cached=cached),32))
            for n in [1,2]:
                jobs.append(('gorder',dict(common,method=method,pin_fraction=.5,queue_k=0,budget=64,new_k=n,gate=1.,combine_cached=False,mode='standalone'),32))
    batch(jobs,screen,'validation_screen.json')
    jobs=[]
    for pool in pools:
        for fam in ['pq','pca']:
            for best in rank(screen['gorder'],pool,fam,32)[:2]:
                for pin,b in itertools.product([0.,.5,.9],[32,64,128]):
                    spec=dict(best['spec'],pin_fraction=pin,budget=b)
                    if key(spec) not in screen['gorder']:jobs.append(('gorder',spec,32))
    batch(jobs,screen,'validation_screen.json')
    finalists={};jobs=[]
    for pool in pools:
        for fam in families:
            for best in rank(screen['gorder'],pool,fam,32)[:2]:jobs.append(('gorder',best['spec'],256))
    batch(jobs,finalists,'validation_finalists.json')
    # Porder confirms the same method family and tunes cache/admission locally.
    jobs=[]
    for pool in pools:
        for fam in families:
            best=rank(finalists['gorder'],pool,fam,256)[0]
            for pin,b in itertools.product([0.,.5,.9],[32,64,128]):
                jobs.append(('porder',dict(best['spec'],pin_fraction=pin,budget=b),32))
    batch(jobs,screen,'validation_screen.json')
    jobs=[]
    for pool in pools:
        for fam in families:
            for best in rank(screen['porder'],pool,fam,32)[:2]:jobs.append(('porder',best['spec'],256))
    batch(jobs,finalists,'validation_finalists.json')
    selections={}
    for layout in ['gorder','porder']:
        selections[layout]={}
        for pool in pools:
            selections[layout][str(pool)]={}
            for fam in families:
                best=rank(finalists[layout],pool,fam,256)[0]
                selections[layout][str(pool)][fam]={**best['spec'],'ledger':best['ledger'],'cache_plan':best['cache_plan'],'validation_us':best['summary']['time_us']}
    freeze={'selections':selections,'selection':'validation only; gate accuracy screening and latency32 screen, full256 finalist selection',
            'fresh_queries':1024,'timing_model':'score_only measured native CPU scorer; common graph controller idealized identically',
            'cost_profile_sha256':hashlib.sha256((R/'cost_profile_frozen.json').read_bytes()).hexdigest(),
            'simulator_sha256':hashlib.sha256((R/'simulator.py').read_bytes()).hexdigest(),
            'experiment_sha256':hashlib.sha256((R/'experiment.py').read_bytes()).hexdigest()}
    save('frozen_selection.json',freeze)
    DATA=load('fresh');SPLIT='fresh';scores.cache_clear();out={};jobs=[]
    for layout,by_pool in selections.items():
        for pool,by_family in by_pool.items():
            for fam,spec in by_family.items():
                clean={k:v for k,v in spec.items() if k not in ('ledger','cache_plan','validation_us')}
                jobs.append((layout,clean,1024))
    batch(jobs,out,'fresh_results.json')
