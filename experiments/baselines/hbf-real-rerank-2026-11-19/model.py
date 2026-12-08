import sys,json,time
from pathlib import Path
import numpy as np
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');sys.path.insert(0,str(R/'baseline'))
from legacy_simulate import simulate
ids=np.load(R/'gpu_t2i_test_p256_r1024_b128_candidates.npz')['ids'];rows=[]
for B in (1,32,128):
 for record in (800,400,200):
  for tr in (2.72,20.):
   for lo in range(0,len(ids),B):
    queries=[{int(p):4096 for p in np.unique(v//(4096//record))} for v in ids[lo:lo+B]]
    r=simulate(queries,banks=256,channels=16,tr=tr,cbw=24000.,slots=2,full=True,outstanding=32)
    rows.append(dict(batch=B,record_bytes=record,tr_us=tr,lo=lo,**r))
 print('model batch',B,flush=True)
Path('hbf_model.json').write_text(json.dumps({'scope':'Hypothetical cold striped bank model, 4KiB full responses, 256 banks/16 channels, 24kB/us/channel, 32 credits/channel, 2 slots; no calibrated physical HBF, no downstream egress limit. Base-ID packed pages, not trained strongest layout. FP32 page model can be held constant to isolate decode; smaller records entail separately repacked storage.', 'rows':rows},indent=2))
