"""Evaluate independent, fully ready rerank queries on remote host only."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from legacy_simulate import simulate
p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--layouts',type=Path,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();trace=np.load(a.trace);ids=trace['ids'][:,:a.width]
assert (ids>=0).all()
report={}
for path in sorted(a.layouts.glob('*.npy')):
 layout=np.load(path,mmap_mode='r');rows=[]
 for qi,row in enumerate(ids):
  assert len(set(map(int,row)))==len(row)
  counts=Counter(map(int,layout[row]));request={pg:n*384 for pg,n in counts.items()}
  result={'qid':qi,'pages':len(counts)}
  for full in (False,True):
   for tr in (1.,2.72,12.):
    z=simulate([request],banks=256,channels=16,tr=tr,cbw=24000.,slots=2,full=full,outstanding=32)
    result[f'time_us_full{int(full)}_tr{tr}']=z['service_us']
  rows.append(result)
 report[path.stem]={'rows':rows,'means':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='qid'}}
a.output.write_text(json.dumps({'host':socket.gethostname(),'width':a.width,'trace':str(a.trace),'layouts':report}))
print({k:v['means'] for k,v in report.items()})
