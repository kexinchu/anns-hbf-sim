from conditional_factors import *
from policy_extensions import run_factor
import multiprocessing as mp,hashlib,time
CONTEXTS={}
def spec(name,parent='pq',k=2,**kw):
    out=dict(name=name,parent=parent,k=k,ready_gate=True,queue_universe='min',page_filter=False,page_order='original');out.update(kw);return out
def factors():
    out=[factor_spec('free'),factor_spec('perfect_parent_k2'),spec('pq_k2_filter',page_filter=True),spec('next_k2_filter',parent='next',page_filter=True),factor_spec('conditional_full'),factor_spec('ordinary')]
    for parent in ('pq','next'):
        for filt in (False,True):out.append(spec(f'{parent}_k2_gateoff_filter{int(filt)}',parent=parent,ready_gate=False,page_filter=filt))
    for parent,k in [('next',1),('next',2),('pq',2)]:out.append(spec(f'{parent}_k{k}_queue8_gateoff',parent=parent,k=k,append_queue8=True,ready_gate=False))
    for parent,k in [('next',1),('next',2),('pq',2)]:out.append(spec(f'{parent}_k{k}_queue8',parent=parent,k=k,append_queue8=True))
    for parent in ('pq','next'):
        for filt in (False,True):out.append(spec(f'{parent}_k2_filter{int(filt)}_deadline',parent=parent,page_filter=filt,page_order='deadline'))
    for parent in ('pq','future'):
        for k in (1,2,4,8,'all'):
            if parent=='pq' and k==2:continue
            out.append(spec(f'{parent}_k{k}',parent=parent,k=k))
    for k in (2,'all'):out.append(spec(f'future_k{k}_drop_never',parent='future',k=k,drop_never_parent=True))
    for filt,order in ((True,'original'),(True,'deadline')):out.append(spec(f'minunion_filter_{order}',parent='original',k='all',page_filter=filt,page_order=order))
    for gate in (True,False):
        for filt,order in ((False,'original'),(True,'original'),(False,'deadline'),(True,'deadline')):
            f=spec(f'allunion_gate{int(gate)}_filter{int(filt)}_{order}',parent='original',k='all');f.update(queue_universe='all',ready_gate=gate,page_filter=filt,page_order=order);out.append(f)
    return out

def task(job):
    layout,factor=job;result=run_factor(CONTEXTS[layout],factor);return layout,result

def save(path,obj):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(path)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--queries',type=int,default=32);a.add_argument('--workers',type=int,default=2);a.add_argument('--names',nargs='*');args=a.parse_args()
    assert 1<=args.workers<=2
    fs=factors()
    if args.names:fs=[f for f in fs if f['name'] in args.names]
    manifest={'host':HOST,'path':str(R),'queries':args.queries,'split':'original fresh first N; post-hoc diagnostic, not independent confirmation','code_sha256':hashlib.sha256((R/'conditional_factors.py').read_bytes()).hexdigest(),'score_cost':0,'hardware':'unchanged','factors':fs,'effect_scope':'paired total query effects; dynamic ready gate changes are interactions, not fixed strata'}
    manifest['helper_sha256']={name:hashlib.sha256((R/name).read_bytes()).hexdigest() for name in ('policy_extensions.py','residual_simulator.py')}
    planhash=hashlib.sha256(json.dumps(fs,sort_keys=True).encode()).hexdigest()[:10]
    save(R/f'factor_plan_{args.queries}_{planhash}.json',manifest)
    CONTEXTS={l:load_context(l,args.queries) for l in ('gorder','porder')}
    index=R/f'factor_screen_{args.queries}.json'
    out=json.loads(index.read_text()) if index.exists() else {};rowdir=R/f'factor_rows_{args.queries}';rowdir.mkdir(exist_ok=True)
    jobs=[(layout,f) for f in fs for layout in ('gorder','porder') if f['name'] not in out.get(layout,{})]
    with mp.get_context('fork').Pool(args.workers) as pool:
        for layout,result in pool.imap_unordered(task,jobs):
            name=result['factor']['name'];save(rowdir/f'{layout}_{name}.json',result)
            summary={k:v for k,v in result.items() if k!='rows'};summary['rows_file']=str(rowdir/f'{layout}_{name}.json');out.setdefault(layout,{})[name]=summary
            save(R/f'factor_screen_{args.queries}.json',out)
            print(layout,name,result['summary']['time_us'],result['summary']['senses'],result['summary']['wrong_prefetch'],flush=True)
