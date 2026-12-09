"""Give each training-optimized page layout its own train-only bank placement."""
import json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
S=R.parent/'hnsw-layout-generalization'
sys.path.insert(0,str(S))
from replay import replay,Config,summarize
from bank_layout import fit_banks
train=json.loads((S/'train4096_io_trace.json').read_text())
val=json.loads((S/'validation_io_trace.json').read_text())
result={}
for name in ['objective_long_0','objective_robust_layout_1000000','objective_supported_layout_1000000']:
 pages=np.fromfile(R/(name+'.bin'),dtype='<u4')
 np.save(R/(name+'.npy'),pages)
 banks=fit_banks(train,pages,slots=1)
 np.save(R/(name+'_banks.npy'),banks)
 rows=replay(val,pages,banks,Config(vector_bytes=512))
 result[name]={'summary':summarize(rows),'per_query':rows}
 print(name,result[name]['summary'],flush=True)
(R/'objective_robust_refit_validation.json').write_text(json.dumps(result,indent=2))
