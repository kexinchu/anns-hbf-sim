"""Paired uncertainty and oracle-headroom accounting for the frozen test set."""
import json
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent
test=json.loads((R/'test_io_full_host0_tr2.72.json').read_text())
validation=json.loads((R/'validation_io_full_host0_tr2.72.json').read_text())
baseline_names=['gorder4096_strict_trained','porder4096_strict_trained','starling4096_strict_trained']
baseline_names=[n for n in baseline_names if n in test and n in validation]
candidate_names=['frontier_strict_trained','frontier4096_strict_trained','frontier_io4096_strict_trained','frontier_train_trained']
best_baseline=min(baseline_names,key=lambda n:validation[n]['summary']['time_us'])
best_candidate=min(candidate_names,key=lambda n:validation[n]['summary']['time_us'])
original=np.array([r['time_us'] for r in test['original_interleave']['per_query']])
baseline=np.array([r['time_us'] for r in test[best_baseline]['per_query']])
candidate=np.array([r['time_us'] for r in test[best_candidate]['per_query']])
oracle=json.loads((R/'oracle_resident_result.json').read_text())
witness=np.mean([r['time_us'] for r in oracle['per_query']['full']])
lower=14.864375
rng=np.random.default_rng(91)
samples=rng.integers(len(original),size=(5000,len(original)))
def difference(a,b):
    delta=a-b
    return {'mean_us':float(delta.mean()),'paired_bootstrap_95pct_us':np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist()}
result={'selection_criterion':'lowest validation mean full-page HBF time, corrected upper HBM residency',
        'best_existing':best_baseline,'best_proposed':best_candidate,
        'original_to_existing':difference(original,baseline),
        'existing_to_proposed':difference(baseline,candidate),
        'oracle_witness_us':witness,'oracle_relaxed_lower_us':lower,
        'existing_oracle_recovery_interval':[(original.mean()-baseline.mean())/(original.mean()-x) for x in [lower,witness]],
        'proposed_oracle_recovery_interval':[(original.mean()-candidate.mean())/(original.mean()-x) for x in [lower,witness]],
        'end_to_end_serial_examples':{str(c):{'original_us':c+original.mean(),'existing_us':c+baseline.mean(),'candidate_us':c+candidate.mean(),'existing_reduction':(original.mean()-baseline.mean())/(c+original.mean())} for c in [0,167.14,500]},
        'test_summaries':{name:record['summary'] for name,record in test.items()}}
(R/'analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='test_summaries'},indent=2))
