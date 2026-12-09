"""Remote-only matched-HBM GPU-cost experiment; never run on a local laptop."""
import socket
HOST=socket.gethostname().lower()
if not (HOST.startswith('cloudsys') or HOST.split('.')[0]=='kexin-server'):
    raise SystemExit('User requires experiments only on cloudsys or kexin-server; this host is forbidden: '+HOST)
import argparse,json,hashlib,multiprocessing as mp,itertools,os,time
from functools import lru_cache
from pathlib import Path
import numpy as np
from remote_experiment import *
DATA=None;PROFILE=None;SPLIT='validation';ROWROOT=None
@lru_cache(None)
def scores(method):return load_scores(SPLIT,method)
def task(job):
    layout,spec,count=job
    flat=scores(spec['method']) if spec['method'] not in ('ordinary','cached_exact') else None
    result=evaluate(DATA[:count],SPLIT,layout,spec,PROFILE,flat)
    return layout,spec,result

def key(spec):return json.dumps(spec,sort_keys=True)
def save(path,obj):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def batch(jobs,output,label,workers):
    jobs=list({(layout,key(spec),count):(layout,spec,count) for layout,spec,count in jobs}.values())
    if not jobs:return
    ROWROOT.mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(workers) as pool:
        for counter,(layout,spec,result) in enumerate(pool.imap_unordered(task,jobs),1):
            name=label+'_'+layout+'_'+hashlib.sha256(key(spec).encode()).hexdigest()[:16]+'.json'
            result['host']=HOST;result['remote_path']=str(ROWROOT/name)
            save(ROWROOT/name,result)
            reduced={k:v for k,v in result.items() if k!='rows'};reduced['rows_file']=str(ROWROOT/name)
            output.setdefault(layout,{})[key(spec)]=reduced
            print(label,layout,spec,result['summary']['time_us'],flush=True)
            if counter%12==0:save(R/(label+'.json'),output)
    save(R/(label+'.json'),output)
def family(spec):
    m=spec['method'];return m if m in ('ordinary','cached_exact') else ('pq' if m.startswith('pq') else 'pca')
def rank(results,pool,fam,mode=None):
    rows=[v for v in results.values() if v['spec']['pool_mib']==pool and family(v['spec'])==fam and (mode is None or v['spec'].get('mode')==mode)]
    return sorted(rows,key=lambda v:v['summary']['time_us'])
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--profile',default='gpu_profile_frozen.json');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();assert 1<=args.workers<=4
    path=Path(args.profile);path=path if path.is_absolute() else R/path
    PROFILE=json.loads(path.read_text())
    scope=json.dumps({k:v for k,v in PROFILE.items() if k not in ('models','exact_cache')}).lower()
    assert any(x in scope for x in ('gpu','cuda','a6000')), 'A measured REMOTE GPU profile is required; old CPU profile forbidden'
    metadata=json.loads((R/'code_metadata.json').read_text())['methods']
    assert set(metadata)<=set(PROFILE['models']), 'GPU profile missing code variants'
    assert PROFILE['exact_cache']['warm_per_vector_us']>=0
    assert PROFILE['common_exact']['warm_by_count_us'], 'primary requires measured pure exact-distance curve'
    DATA=load('validation');gates=json.loads((R/'gate_validation_diagnosis.json').read_text())
    manifest={'host':HOST,'remote_root':str(R),'profile':str(path),'profile_sha256':sha(path),
              'experiment_sha256':sha(R/'remote_experiment.py'),'simulator_sha256':sha(R/'scenario_simulator.py'),
              'code_metadata_sha256':sha(R/'code_metadata.json'),'trace_metadata_sha256':sha(R/'trace_metadata.json'),
              'execution':'remote only; GPU-component measured costs with modeled HBF service; not physical HBF E2E',
              'timing':'all methods pay remaining exact-vector scoring after demand; early resident exact scoring credited; graph controller idealized equally',
              'workers':args.workers,'fresh_latency_opened':False}
    save(R/'remote_run_manifest.json',manifest);ROWROOT=R/'remote_rows'
    pools=[8,16,32];families=['ordinary','cached_exact','pq','pca'];screen={};jobs=[]
    for pool in pools:
        common=dict(pool_mib=pool,timing_kind='score_only',full_distance_cost=True,mode='hybrid')
        for method in ['ordinary','cached_exact']:
            for pin,k,b in itertools.product([0.,.5,.9],[4,8],[32,64,128]):
                for n in ([1,2] if method=='cached_exact' else [1]):
                    jobs.append(('gorder',dict(common,method=method,pin_fraction=pin,queue_k=k,budget=b,new_k=n),32))
        for method in metadata:
            if not ledger(pool,metadata[method])['feasible']:continue
            bestgates=sorted(gates[method]['gates'],key=lambda g:-gates[method]['gates'][g]['accuracy'])[:2]
            for gate,n in itertools.product(bestgates,[1,2]):
                jobs.append(('gorder',dict(common,method=method,pin_fraction=.5,queue_k=8,budget=64,new_k=n,gate=float(gate),combine_cached=True),32))
            for n in [1,2]:
                jobs.append(('gorder',dict(common,method=method,pin_fraction=.5,queue_k=0,budget=64,new_k=n,gate=1.,combine_cached=False,mode='standalone'),32))
    batch(jobs,screen,'remote_validation_screen',args.workers)
    jobs=[]
    for pool in pools:
        for fam in ['pq','pca']:
            for best in rank(screen['gorder'],pool,fam)[:2]+rank(screen['gorder'],pool,fam,'standalone')[:1]:
                for pin,b in itertools.product([0.,.5,.9],[32,64,128]):
                    spec=dict(best['spec'],pin_fraction=pin,budget=b)
                    if key(spec) not in screen['gorder']:jobs.append(('gorder',spec,32))
    batch(jobs,screen,'remote_validation_screen',args.workers)
    finalists={};jobs=[];seen=set()
    for pool in pools:
        for fam in families:
            candidates=rank(screen['gorder'],pool,fam)[:2]
            if fam in ('pq','pca'):candidates+=rank(screen['gorder'],pool,fam,'standalone')[:1]
            for best in candidates:
                k=key(best['spec'])
                if k not in seen:jobs.append(('gorder',best['spec'],256));seen.add(k)
    batch(jobs,finalists,'remote_validation_finalists',args.workers)
    jobs=[]
    for pool in pools:
        for fam in families:
            best=rank(finalists['gorder'],pool,fam)[0]
            for pin,b in itertools.product([0.,.5,.9],[32,64,128]):
                jobs.append(('porder',dict(best['spec'],pin_fraction=pin,budget=b),32))
    batch(jobs,screen,'remote_validation_screen',args.workers)
    jobs=[]
    for pool in pools:
        for fam in families:
            for best in rank(screen['porder'],pool,fam)[:2]:jobs.append(('porder',best['spec'],256))
    batch(jobs,finalists,'remote_validation_finalists',args.workers)
    selections={};mode_summary={}
    for layout in ['gorder','porder']:
        selections[layout]={}
        for pool in pools:
            selections[layout][str(pool)]={}
            for fam in families:
                best=rank(finalists[layout],pool,fam)[0]
                selections[layout][str(pool)][fam]={**best['spec'],'ledger':best['ledger'],'cache_plan':best['cache_plan'],'validation_us':best['summary']['time_us']}
    for pool in pools:
        mode_summary[str(pool)]={fam:{mode:(rank(finalists['gorder'],pool,fam,mode)[0] if rank(finalists['gorder'],pool,fam,mode) else None) for mode in ['standalone','hybrid']} for fam in ['pq','pca']}
    freeze={'selections':selections,'host':HOST,'remote_path':str(R),'profile_sha256':sha(path),
            'selection':'validation32 screen; full256 finalist; Porder locally tunes Gorder-selected method family',
            'fresh_queries':1024,'fresh_latency_read_before_freeze':False,'manifest':'remote_run_manifest.json'}
    cold_controls={layout:{pool:{fam:dict({k:v for k,v in spec.items() if k not in ('ledger','cache_plan','validation_us')},pin_fraction=0.) for fam,spec in families.items()} for pool,families in pools.items()} for layout,pools in selections.items()}
    freeze['predeclared_no_pin_controls']=cold_controls
    save(R/'remote_mode_comparison.json',mode_summary);save(R/'remote_frozen_selection.json',freeze)
    DATA=load('fresh');SPLIT='fresh';scores.cache_clear();out={};jobs=[]
    for layout,by_pool in selections.items():
        for pool,by_family in by_pool.items():
            for fam,spec in by_family.items():
                clean={k:v for k,v in spec.items() if k not in ('ledger','cache_plan','validation_us')}
                jobs.append((layout,clean,1024))
    batch(jobs,out,'remote_fresh_index',args.workers)
    jobs=[];controls={}
    for layout,by_pool in cold_controls.items():
        for pool,by_family in by_pool.items():
            for fam,spec in by_family.items():
                clean={k:v for k,v in spec.items() if k not in ('ledger','cache_plan','validation_us')}
                jobs.append((layout,clean,256))
    batch(jobs,controls,'remote_no_pin_controls',args.workers)
    manifest['fresh_latency_opened']=True;manifest['completed']=True;save(R/'remote_run_manifest.json',manifest)
    print('REMOTE_EXPERIMENT_COMPLETE',HOST,flush=True)
