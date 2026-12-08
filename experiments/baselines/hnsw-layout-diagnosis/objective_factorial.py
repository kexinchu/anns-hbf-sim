"""Validation-only crossed page composition and bank assignment attribution."""
import json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;S=R.parent/'hnsw-layout-generalization'
sys.path.insert(0,str(S))
from replay import Config,replay,summarize
trace=json.loads((S/'validation_io_trace.json').read_text())
names={'gorder':'objective_long_0','supported':'objective_supported_layout_1000000'}
out={}
for p,pname in names.items():
 for b,bname in names.items():
  pages=np.load(R/(pname+'.npy'));banks=np.load(R/(bname+'_banks.npy'))
  rows=replay(trace,pages,banks,Config(vector_bytes=512))
  out[p+'_pages_'+b+'_banks']={'summary':summarize(rows),'per_query':rows}
  print(p,b,out[p+'_pages_'+b+'_banks']['summary']['time_us'],flush=True)
(R/'objective_factorial_validation.json').write_text(json.dumps(out,indent=2))
