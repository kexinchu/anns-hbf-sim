"""Load immutable causal traces and construct same-budget shared policies."""
from shared_simulator import Config,run_stream
from pathlib import Path
import sys,json,gzip
import numpy as np
R=Path(__file__).resolve().parent;BASE=R.parent;sys.path.insert(0,str(BASE))
import candidate_twophase_experiment as E
from shared_load_ledger import shared_ledger
from budget import cache_plan,pinned_mask

def prepare_context(layout='gorder',family='ordinary',split='validation',limit=None,spec=None,max_active=32,gpu_mode='persistent_serial_lane1',gpu_max_batch=1):
    frozen=json.loads((BASE/'candidate_final_frozen.json').read_text())['selections'][layout]
    chosen=frozen['ordinary' if family=='ordinary' else 'candidate'];spec=dict(chosen['spec'] if spec is None else spec)
    assert spec['method'] in ('ordinary','pq8t') and not spec.get('combine_cached',False)
    profile=json.loads(Path(chosen['profile_path']).read_text())
    source=E.load(split,limit);vp,banks=E.maps(layout)
    account=shared_ledger(spec['method'],spec.get('pool_mib',16),max_active=max_active)
    plan=cache_plan(account['incremental'],spec.get('pin_fraction',0.));pins=pinned_mask(np.load(BASE/f'{layout}_train_hot_order.npy'),plan['pinned_pages'])
    if spec['method']=='pq8t':
        flat=E.load_scores(split,'pq8t');scores=[E.query_scores(flat,i) for i in range(len(source))]
        assert all(int(flat['query_ids'][i])==q['query_id'] for i,q in enumerate(source))
    else:scores=[None]*len(source)
    works=[]
    for q in source:
        assert max(q['compute_counts'],default=0)<=32 and sum(q['compute_counts'])<=16384
        works.append({'query_id':q['query_id'],'demands':[[v for v in w if not pins[vp[v]]] for w in q['demands']],'predictions':[[] for _ in q['demands']],'compute_counts':q['compute_counts'],'frontier_nodes':q['frontier_nodes']})
    def factory(work,qi,request_id):
        p=E.CausalPolicy(source[qi],vp,pins,spec,profile,scores[qi]);p.page_bank=banks;return p
    cfg=Config(host_cache_pages=plan['lru_pages'],max_active=max_active,per_query_spec_window=spec.get('budget',128),exact_cost_by_count=profile['common_exact']['warm_by_count_us'],gpu_mode=gpu_mode,gpu_max_batch=gpu_max_batch)
    gpu_profile=json.loads((BASE/'multiquery/shared_gpu_service_profile.json').read_text())
    return dict(queries=works,source_queries=source,vector_page=vp,page_bank=banks,config=cfg,policy_factory=factory,gpu_profile=gpu_profile,ledger=account,cache_plan=plan,spec=spec,layout=layout,split=split)

def run_context(context,requests,config=None):
    return run_stream(context['queries'],requests,context['vector_page'],context['page_bank'],config or context['config'],context['policy_factory'],context['gpu_profile'])
