import copy,json
import numpy as np
from conditional_factors import *
for layout in ('gorder','porder'):
    ctx=load_context(layout,4);profile=copy.deepcopy(ctx['profile']);mp=profile['models']['pq8t']
    for key in ('prep_us','cold_prep_us','score_select_us_perwave','cold_score_select_us_perwave'):mp[key]=0.
    for key in ('score_select_us_perwave_by_k','cold_score_select_us_perwave_by_k'):mp[key]={k:0. for k in mp[key]}
    old=E.evaluate(ctx['queries'],'fresh',layout,ctx['spec'],profile,ctx['flat'])
    new=run_factor(ctx,'free')
    for a,b in zip(old['rows'],new['rows']):
        for k in ('time_us','senses','wrong_prefetch','prefetch_issued'):assert abs(a[k]-b[k])<1e-8,(layout,k,a[k],b[k])
    oracle=run_factor(ctx,'conditional_full');prior=json.loads((BASE/'remote_oracle_budget_fresh.json').read_text())[layout]['16']['conditional_pq']['rows'][:4]
    for a,b in zip(prior,oracle['rows']):
        for k in ('time_us','senses','wrong_prefetch','prefetch_issued'):assert abs(a[k]-b[k])<1e-8,(layout,k,a[k],b[k])
    print(layout,'FREE_AND_CONDITIONAL_ORACLE_EXACT_REPRODUCTION',flush=True)
