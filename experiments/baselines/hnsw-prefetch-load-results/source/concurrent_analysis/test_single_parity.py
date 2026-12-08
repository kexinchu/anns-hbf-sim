from shared_context import *
from dataclasses import replace
import twophase_scenario_simulator as old
import time
out=[]
for layout in ('gorder','porder'):
 for family in ('ordinary','candidate'):
    ctx=prepare_context(layout,family,limit=4,max_active=32)
    cfg=ctx['config'];oldcfg=old.Config(host_cache_pages=cfg.host_cache_pages,exact_cost_by_count=cfg.exact_cost_by_count)
    for qi,q in enumerate(ctx['queries']):
        before=old.replay_query(q,ctx['vector_page'],ctx['page_bank'],oldcfg,policy=ctx['policy_factory'](q,qi,0),budget=cfg.per_query_spec_window)
        after=run_context(ctx,[{'request_id':0,'query_index':qi,'arrival_us':0.}]);z=after['global']
        for key,a,b in [('time_us',before['time_us'],after['requests'][0]['response_us']),('senses',before['senses'],z['senses']),('page_outputs',before['page_outputs'],z['page_outputs']),('prefetch_issued',before['prefetch_issued'],z.get('prefetch_issued',0)),('wrong_prefetch',before['wrong_prefetch'],z['globally_unused_prefetch'])]:
            assert abs(a-b)<1e-7,(layout,family,qi,key,a,b)
        print(layout,family,qi,'PARITY',before['time_us'],flush=True)
        out.append({'layout':layout,'family':family,'query_index':qi,'parity':True})
(R/'single_query_parity.json').write_text(json.dumps(out,indent=2))
