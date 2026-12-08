"""CPU setup: cluster existing 4096 leaf centroids into a fixed two-level directory."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from types import SimpleNamespace
p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--parents',type=int,default=64);a=p.parse_args()
x=np.load(a.export/'centers.npy');rng=np.random.default_rng(20261124);centers=x[rng.choice(len(x),a.parents,replace=False)].copy()
for iteration in range(40):
 dist=np.sum(x*x,axis=1)[:,None]+np.sum(centers*centers,axis=1)[None,:]-2*x@centers.T;labels=np.argmin(dist,axis=1);nxt=np.stack([x[labels==j].mean(0) if np.any(labels==j) else centers[j] for j in range(a.parents)])
 if np.array_equal(nxt,centers):break
 centers=nxt
km=SimpleNamespace(cluster_centers_=centers,labels_=labels)
np.save(a.export/'parent_centers.npy',km.cluster_centers_.astype('f4'));np.save(a.export/'leaf_parent.npy',km.labels_.astype('i4'))
(a.export/'regions.json').write_text(json.dumps(dict(parents=a.parents,leaf_count=len(x),training='Existing coarse centroids only; no evaluation queries.',seed=20261124,source_centers_sha256=hashlib.sha256(x.tobytes()).hexdigest(),leaf_counts=np.bincount(km.labels_,minlength=a.parents).tolist()),indent=2))
