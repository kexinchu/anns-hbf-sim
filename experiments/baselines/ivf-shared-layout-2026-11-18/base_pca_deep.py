"""DEEP384B/cap10 base-only, unscaled per-cell PCA with matched recursive packing. Remote only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='4'
import socket
assert socket.gethostname().startswith('cloudsys01')
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True);t0=time.monotonic();cap=10
labels=np.load(a.data/'base_labels.npy');centers=np.load(a.data/'centroids.npy');n=len(labels)
header=np.fromfile(a.base,dtype='<u4',count=2);assert tuple(header)==(10000000,96);assert n==int(header[0])
base=np.memmap(a.base,'<f4','r',offset=8,shape=tuple(header));order=np.argsort(labels,kind='stable');ends=np.r_[0,np.flatnonzero(np.diff(labels[order]))+1,n]
def partition(ids,features):
    if len(ids)<=cap:return ids
    axis=np.var(features[ids],axis=0).argmax();mid=max(cap,(len(ids)//(2*cap))*cap)
    loc=np.lexsort((ids,features[ids,axis]));left=ids[loc[:mid]];right=ids[loc[mid:]]
    return np.concatenate((partition(left,features),partition(right,features)))
parts=[];max_orth_error=0.;max_trace_error=0.
for j,(lo,hi) in enumerate(zip(ends[:-1],ends[1:])):
    ids=order[lo:hi];cid=int(labels[ids[0]]);x=np.asarray(base[ids],dtype=np.float64)
    centered=x-x.mean(0);cov=centered.T@centered/len(x);cov=(cov+cov.T)/2
    eig,vec=np.linalg.eigh(cov);features=(x-centers[cid])@vec
    # Unscaled rotation: retain all dimensions and check orthonormality/variance.
    orth=float(np.max(np.abs(vec.T@vec-np.eye(x.shape[1]))));max_orth_error=max(max_orth_error,orth);assert orth<1e-10
    err=float(abs(np.var(features,axis=0).sum()-np.trace(cov)));max_trace_error=max(max_trace_error,err);assert np.isclose(np.var(features,axis=0).sum(),np.trace(cov),rtol=1e-10,atol=1e-12)
    parts.append(ids[partition(np.arange(len(ids)),features)])
    if j%128==0:print(json.dumps(dict(lists=j,elapsed_s=time.monotonic()-t0)),flush=True)
permutation=np.concatenate(parts);assert np.array_equal(np.sort(permutation),np.arange(n))
pages=np.empty(n,dtype='int32');pages[permutation]=np.arange(n)//cap
occupancy=np.bincount(pages);assert len(occupancy)==1000000 and np.all(occupancy==10)
out=a.output/'base_local_pca.npy';assert not out.exists();np.save(out,pages)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
meta=dict(method='unscaled per-IVF-cell PCA fitted solely to base vectors in that cell',query_files_read=[],centering='covariance uses base cell mean; rotated packing features subtract existing cell centroid',packing='identical recursive largest-variance median splits, capacity10; global concatenation preserves identical cross-cell tail rule',base=dict(path=str(a.base),bytes=a.base.stat().st_size,mtime_ns=a.base.stat().st_mtime_ns),labels_sha256=digest(a.data/'base_labels.npy'),centers_sha256=digest(a.data/'centroids.npy'),source_sha256=digest(Path(__file__)),output_sha256=digest(out),pages_sha256=hashlib.sha256(pages.tobytes()).hexdigest(),vectors=n,pages=len(occupancy),occupancy_min=int(occupancy.min()),occupancy_max=int(occupancy.max()),max_orth_error=max_orth_error,max_trace_error=max_trace_error,elapsed_s=time.monotonic()-t0,threads=4)
(a.output/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
