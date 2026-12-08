import socket
assert socket.gethostname().startswith('cloudsys')
import json,time,hashlib
from pathlib import Path
from twophase_remote_experiment import *
R=Path(__file__).resolve().parent
profile=json.loads((R/'gpu_cost_profile_optimized_frozen.json').read_text());frozen=json.loads((R/'remote_frozen_selection.json').read_text())['selections']['gorder']['16']
clean=lambda v:{k:x for k,x in v.items() if k not in ['ledger','cache_plan','validation_us']}
base=clean(frozen['pq']);hybrid=dict(base,mode='hybrid',queue_k=8)
specs={'ordinary_frozen':clean(frozen['ordinary']),'pq_standalone_frozen':base,'hybrid_singlephase':hybrid,'hybrid_twophase':dict(hybrid,two_phase=True)}
queries=load('validation');flat=load_scores('validation','pq8t');out={'scope':'post-freeze validation-only diagnostic; no fresh inputs or retuning','host':socket.gethostname(),'models':{},'hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'twophase_remote_experiment.py',R/'twophase_scenario_simulator.py',R/'gpu_cost_profile_optimized_frozen.json',R/'remote_frozen_selection.json']}}
for name,spec in specs.items():
 result=evaluate(queries,'validation','gorder',spec,profile,None if spec['method']=='ordinary' else flat)
 out['models'][name]=result
 (R/'twophase_validation_results.json').write_text(json.dumps(out,indent=2))
 print(name,result['summary'],flush=True)
