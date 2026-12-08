import socket,json
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
r={}
for width in (50000,100000):
 z=np.load(f'/data/bigann1b-gate/candidate-bank-sensitivity-{width}.npz')
 h=z['striped_1024_counts'];p=z['page_counts']
 assert h.shape==(10000,1024) and np.array_equal(h.sum(1),p)
 r[width]={'query_count':len(p),'mean_pages':float(p.mean()),'median_pages':float(np.median(p)), 'mean_max_bank':float(h.max(1).mean()),'perfect_balancing_mean_max_bank':float(np.ceil(p/1024).mean()),'scope':'existing seen official 10k queries; histogram only; not independent new test or layout fit'}
Path('/home/kexin/ivf-shared-layout-2026-11-18/bigann_audit.json').write_text(json.dumps(r,indent=2));print(r)
