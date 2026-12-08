"""Validation-only remote matched page accounting; no HBF timing claim."""
import socket
assert socket.gethostname().startswith('cloudsys01')
import numpy as np,json,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
ids=np.load(a.root/'data/validation_trace.npz')['ids'][:,:512]
paths=list((a.root/'metric_layouts').glob('*.npy'))+[a.root/'layouts'/f'{s}.npy' for s in ['ivf_radial','ivf_projection','ivf_recursive_geometry','train_coaccess','ivf_packed']]
counts={}
for path in paths:
    m=np.load(path,mmap_mode='r');counts[path.stem]=np.array([len(np.unique(m[row])) for row in ids])
ref=counts['ivf_recursive_geometry'];result={}
for name,c in counts.items():
    delta=ref-c;ci=1.96*delta.std(ddof=1)/np.sqrt(len(c))
    result[name]={'mean_pages':float(c.mean()),'p95_pages':float(np.quantile(c,.95)),'page_reduction_vs_geometry':float(1-c.mean()/ref.mean()),'paired_mean_pages_saved':float(delta.mean()),'paired_95ci_pages_saved':[float(delta.mean()-ci),float(delta.mean()+ci)],'fraction_better':float(np.mean(delta>0))}
report={'host':socket.gethostname(),'split':'validation','queries':len(ids),'R':512,'nprobe':64,'results':result,'limits':'Fixed ready candidate trace, page accounting only; no dynamic pruning, sense contention, or end-to-end measurement.'}
(a.root/'metric_validation.json').write_text(json.dumps(report,indent=2))
np.savez(a.root/'metric_validation_perquery.npz',**counts)
print(json.dumps(report,indent=2))
