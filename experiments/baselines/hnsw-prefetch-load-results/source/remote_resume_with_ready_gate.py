"""Validation-only extension requested before any fresh latency was read."""
import remote_run_experiments as d
from remote_run_experiments import *

def restore(label):
    out={}
    for p in (R/'remote_rows').glob(label+'_*.json'):
        rec=json.loads(p.read_text());layout='gorder' if '_gorder_' in p.name else 'porder'
        reduced={k:v for k,v in rec.items() if k!='rows'};reduced['rows_file']=str(p)
        out.setdefault(layout,{})[key(rec['spec'])]=reduced
    return out
if __name__=='__main__':
    assert not (R/'remote_frozen_selection.json').exists(), 'must freeze exactly once before fresh'
    profile=R/'gpu_cost_profile_optimized_frozen.json'
    d.PROFILE=json.loads(profile.read_text());d.DATA=load('validation');d.SPLIT='validation';d.ROWROOT=R/'remote_rows'
    screen=restore('remote_validation_screen');finalists=restore('remote_validation_finalists')
    pools=[8,16,32];families=['ordinary','cached_exact','pq','pca'];jobs=[]
    # Complete interrupted Porder final validation, using the existing screen.
    for pool in pools:
        for fam in families:
            for best in rank(screen['porder'],pool,fam)[:2]:
                if key(best['spec']) not in finalists.get('porder',{}):jobs.append(('porder',best['spec'],256))
    batch(jobs,finalists,'remote_validation_finalists',4)
    jobs=[]
    for layout in ('gorder','porder'):
        for pool in pools:
            for fam in ('pq','pca'):
                candidates=rank(screen[layout],pool,fam)[:2]+rank(screen[layout],pool,fam,'standalone')[:1]
                for best in candidates:jobs.append((layout,dict(best['spec'],skip_ready_frontier=True,ready_queue_k=8),32))
    batch(jobs,screen,'remote_validation_screen',4)
    jobs=[]
    for layout in ('gorder','porder'):
        for pool in pools:
            for fam in ('pq','pca'):
                gated={k:v for k,v in screen[layout].items() if v['spec'].get('skip_ready_frontier')}
                candidates=rank(gated,pool,fam)[:2]+rank(gated,pool,fam,'standalone')[:1]
                for best in candidates:
                    if key(best['spec']) not in finalists[layout]:jobs.append((layout,best['spec'],256))
    batch(jobs,finalists,'remote_validation_finalists',4)
    selections={};modes={}
    for layout in ('gorder','porder'):
        selections[layout]={};modes[layout]={}
        for pool in pools:
            selections[layout][str(pool)]={};modes[layout][str(pool)]={}
            for fam in families:
                best=rank(finalists[layout],pool,fam)[0]
                selections[layout][str(pool)][fam]={**best['spec'],'ledger':best['ledger'],'cache_plan':best['cache_plan'],'validation_us':best['summary']['time_us']}
            for fam in ('pq','pca'):
                modes[layout][str(pool)][fam]={mode:(rank(finalists[layout],pool,fam,mode)[0] if rank(finalists[layout],pool,fam,mode) else None) for mode in ('standalone','hybrid')}
    clean=lambda s:{k:v for k,v in s.items() if k not in ('ledger','cache_plan','validation_us')}
    cold={layout:{pool:{fam:dict(clean(s),pin_fraction=0.) for fam,s in ff.items()} for pool,ff in pp.items()} for layout,pp in selections.items()}
    frozen={'selections':selections,'host':HOST,'remote_path':str(R),'profile_sha256':sha(profile),'fresh_queries':1024,'fresh_latency_read_before_freeze':False,'selection':'initial32 screen / full256 finalists; metadata-only all-resident gate added and screened BEFORE any fresh latency opened','predeclared_no_pin_controls':cold}
    save(R/'remote_mode_comparison.json',modes);save(R/'remote_frozen_selection.json',frozen)
    manifest=json.loads((R/'remote_run_manifest.json').read_text());manifest['initial_policy_sha256']=manifest['experiment_sha256'];manifest['experiment_sha256']=sha(R/'remote_experiment.py');manifest['validation_extension']='ready-frontier metadata gate; no test latency read';manifest['fresh_latency_opened']=False;save(R/'remote_run_manifest.json',manifest)
    d.DATA=load('fresh');d.SPLIT='fresh';d.scores.cache_clear()
    jobs=[(layout,clean(s),1024) for layout,pp in selections.items() for pool,ff in pp.items() for fam,s in ff.items()]
    batch(jobs,{},'remote_fresh_index',4)
    jobs=[(layout,clean(s),256) for layout,pp in cold.items() for pool,ff in pp.items() for fam,s in ff.items()]
    batch(jobs,{},'remote_no_pin_controls',4)
    manifest['fresh_latency_opened']=True;manifest['completed']=True;save(R/'remote_run_manifest.json',manifest)
    print('REMOTE_EXPERIMENT_COMPLETE_READY_GATE',HOST,flush=True)
