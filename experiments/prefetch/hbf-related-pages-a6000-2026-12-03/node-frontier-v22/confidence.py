import numpy as np,json
from pathlib import Path
x=np.load('features.npy',mmap_mode='r');p=np.load('predictions.npz');q=x[:,0].astype(int);valid=(q>=5000)&(x[:,1]>=2);early=valid&(x[:,6]>0);y=x[:,4]>0;den=np.bincount(q[valid&y]-5000,minlength=5000);rng=np.random.default_rng(22);indices=rng.integers(0,5000,(500,5000));out={}
for name in p.files:
 sel=p[name]&early;n=np.bincount(q[sel]-5000,minlength=5000);t=np.bincount(q[sel&y]-5000,minlength=5000);tp=t[indices].sum(axis=1);pr=tp/n[indices].sum(axis=1);re=tp/den[indices].sum(axis=1);out[name]={'precision_query_bootstrap_95':np.percentile(pr,[2.5,97.5]).tolist(),'fresh_next_parent_coverage_query_bootstrap_95':np.percentile(re,[2.5,97.5]).tolist()}
Path('confidence.json').write_text(json.dumps(out,indent=2))
