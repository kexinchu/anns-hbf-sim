from pathlib import Path
import json
import sys
import numpy as np
R=Path(__file__).resolve().parent
D=R.parent/'hnsw-layout-generalization'
sys.path.insert(0,str(D))
from replay import Config,replay,summarize
traces=json.loads((D/'validation_io_trace.json').read_text())
pages=np.load(D/'layouts/gorder.npy')//8
cfg=Config(vector_bytes=512)
candidates={'initial':np.load(D/'layouts/gorder4096_strict_banks.npy')}
for steps in [500000,1000000,1500000,2000000]:
    candidates[str(steps)]=np.load(R/f'bank_swap_{steps}.npy')
results={}
for name,banks in candidates.items():
    rows=replay(traces,pages,banks,cfg)
    results[name]={'summary':summarize(rows),'per_query':rows}
    print(name,results[name]['summary']['time_us'],flush=True)
best=min(results,key=lambda n:results[n]['summary']['time_us'])
np.save(R/'bank_selected.npy',candidates[best])
(R/'bank_selection.json').write_text(json.dumps({'selected':best,'criterion':'validation mean time, including unchanged baseline'},indent=2))
(R/'bank_validation.json').write_text(json.dumps(results,indent=2))
