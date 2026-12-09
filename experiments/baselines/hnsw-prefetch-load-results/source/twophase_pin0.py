import socket
assert socket.gethostname().startswith('cloudsys')
import json
from pathlib import Path
from twophase_remote_experiment import *
R=Path(__file__).resolve().parent;p=json.loads((R/'gpu_cost_profile_optimized_frozen.json').read_text());f=json.loads((R/'remote_frozen_selection.json').read_text())['selections']['gorder']['16']['ordinary'];s={k:v for k,v in f.items() if k not in ['ledger','cache_plan','validation_us']};s['pin_fraction']=0.
r=evaluate(load('validation'),'validation','gorder',s,p)
(R/'twophase_ordinary_pin0.json').write_text(json.dumps(r,indent=2));print(r['summary'],flush=True)
