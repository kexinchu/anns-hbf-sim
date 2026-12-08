"""Select a training-only swap checkpoint using independent validation queries."""
import json
from pathlib import Path
import sys
import numpy as np
R=Path(__file__).resolve().parent
S=R.parent/'hnsw-layout-generalization'
sys.path.insert(0,str(S))
from replay import Config,replay,summarize
banks=np.load(S/'layouts/gorder4096_strict_banks.npy')
trace=json.loads((S/'validation_io_trace.json').read_text())
config=Config(vector_bytes=512,sense_us=2.72)
files=sorted(R.glob('objective_block_layout_*.bin'),key=lambda x:int(x.stem.split('_')[-1]))
result={}
for file in files:
 p=np.fromfile(file,dtype='<u4')
 rows=replay(trace,p,banks,config)
 info=summarize(rows)
 result[file.stem]={'summary':info,'per_query':rows}
 print(file.stem,info['time_us'],info['sense_waves'],flush=True)
(R/'objective_block_validation.json').write_text(json.dumps(result,indent=2))
best=min(result,key=lambda n:result[n]['summary']['time_us'])
np.save(R/'objective_block_selected.npy',np.fromfile(R/(best+'.bin'),dtype='<u4'))
(R/'objective_block_selection.json').write_text(json.dumps({'best':best,'criterion':'minimum validation mean modeled HBF time, fixed Gorder4096 bank mapping','baseline':'objective_block_layout_0','selected_validation':result[best]['summary']},indent=2))
print('selected',best,flush=True)
