import json
from run_causal import *
freeze=json.loads((R/'causal_frozen_selection.json').read_text());q=load('holdout')[:256]
cfg=Config(host_cache_pages=0,skip_resident_prefetch=True)
out={'scope':'fixed frozen policies, holdout prefix256, bank-resident-aware no-host sensitivity; first prefetch full4KB output still charged','config':cfg.__dict__,'results':{}}
for layout,(p,b) in layouts().items():
 out['results'][layout]={}
 specs={'none':dict(policy='none',budget=0),**freeze['specifications'][layout]}
 for family,spec in specs.items():
  out['results'][layout][family]=evaluate(q,p,b,spec,cfg)
  print(layout,family,out['results'][layout][family]['summary']['time_us'],flush=True)
  save('host0_resident_aware.json',out)
