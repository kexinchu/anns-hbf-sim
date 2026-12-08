"""Evaluate predeclared mechanisms on 1024 newly excluded confirmation queries."""
import json
from pathlib import Path
import sys
import numpy as np
R=Path(__file__).resolve().parent
S=R.parent/'hnsw-layout-generalization'
sys.path.insert(0,str(S))
from replay import Config,replay,summarize
cfg=Config(vector_bytes=512)
trace=json.loads((R/'confirm_trace.json').read_text())
gorder=np.load(S/'layouts/gorder.npy')//8
methods={
 'gorder_previous':(gorder,np.load(S/'layouts/gorder4096_strict_banks.npy')),
 'porder_previous':(np.load(S/'layouts/porder4096_strict.npy')//8,np.load(S/'layouts/porder4096_strict_banks.npy')),
 'bank_critical_selected':(gorder,np.load(R/'bank_selected.npy')),
}
for name in ['objective_long_0','objective_long_5000000','objective_block_layout_2000000',
             'objective_robust_layout_1000000','objective_supported_layout_1000000']:
    methods[name]=(np.load(R/f'{name}.npy'),np.load(R/f'{name}_banks.npy'))
validation={}
for file in ['objective_refit_validation.json','objective_robust_refit_validation.json']:
    validation.update(json.loads((R/file).read_text()))
validation['gorder_previous']={'summary':{'time_us':223.83595833333328}}
validation['porder_previous']={'summary':{'time_us':226.4048333333333}}
bank=json.loads((R/'bank_validation.json').read_text())
selected=json.loads((R/'bank_selection.json').read_text())['selected']
validation['bank_critical_selected']=bank[selected]
best=min(methods,key=lambda n:validation[n]['summary']['time_us'])
(R/'confirm_frozen_selection.json').write_text(json.dumps({'selected_on_validation':best,
 'validation_us':{name:validation[name]['summary']['time_us'] for name in methods},
 'confirm_ids':'confirm_query_ids.npy','adaptation_after_confirmation':False},indent=2))
out={}
for name,(pages,banks) in methods.items():
    assert np.array_equal(np.bincount(pages),np.full(125000,8))
    rows=replay(trace,pages,banks,cfg)
    out[name]={'summary':summarize(rows),'per_query':rows}
    print(name,out[name]['summary']['time_us'],out[name]['summary']['sense_waves'],flush=True)
(R/'confirmation_results.json').write_text(json.dumps(out,indent=2))
rng=np.random.default_rng(20261115)
samples=rng.integers(1024,size=(5000,1024))
base=np.array([r['time_us'] for r in out['objective_long_0']['per_query']])
stats={}
for name,result in out.items():
    elapsed=np.array([r['time_us'] for r in result['per_query']])
    delta=base-elapsed
    stats[name]={'improvement_vs_refit_gorder_us':float(delta.mean()),
                 'paired_bootstrap95_us':np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist(),
                 'summary':result['summary']}
(R/'confirmation_summary.json').write_text(json.dumps(stats,indent=2))
