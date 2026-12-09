"""Independent CPU/FP64 spot check; not a retrieval performance benchmark."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
os.environ.setdefault('OMP_NUM_THREADS', '8')
import argparse, hashlib, json, struct, time
from pathlib import Path
import numpy as np

def fbin(path):
    with open(path, 'rb') as f:
        n, d = struct.unpack('<II', f.read(8))
    assert Path(path).stat().st_size == 8 + n*d*4
    return np.memmap(path, dtype='<f4', mode='r', offset=8, shape=(n,d))

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(16 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data', default='/home/kec23008/ANNS-Data/LAION10M')
    p.add_argument('--gt', default='/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')
    p.add_argument('--output', required=True)
    args=p.parse_args()
    root=Path(args.data)
    x=fbin(root/'base.10M.fbin'); q=fbin(root/'query.10k.fbin')
    qi=np.array([0,511,512,1000,2048,3072,4095,4607])
    qq=np.asarray(q[qi], dtype=np.float64)
    qnorm=np.einsum('ij,ij->i',qq,qq)
    best=np.full((len(qi),10),np.inf); ids=np.full((len(qi),10),-1,np.int64)
    started=time.perf_counter()
    for start in range(0,len(x),65536):
        block=np.asarray(x[start:start+65536],dtype=np.float64)
        dist=qnorm[:,None]+np.einsum('ij,ij->i',block,block)[None,:]-2*(qq@block.T)
        sel=np.argpartition(dist,9,axis=1)[:,:10]
        vals=np.take_along_axis(dist,sel,axis=1)
        merged=np.concatenate([best,vals],axis=1)
        mi=np.concatenate([ids,sel+start],axis=1)
        pick=np.argsort(merged,axis=1,kind='stable')[:,:10]
        best=np.take_along_axis(merged,pick,axis=1)
        ids=np.take_along_axis(mi,pick,axis=1)
    old=np.load(args.gt)[qi,:10]
    rows=[dict(query=int(i),set_equal=bool(set(a)==set(b)),ordered_equal=bool(np.array_equal(a,b)),fp64_ids=a.tolist(),existing_ids=b.tolist(),fp64_distances=d.tolist()) for i,a,b,d in zip(qi,ids,old,best)]
    out=dict(kind='CPU FP64 ground-truth spot check, not timed ANN search',shape=list(x.shape),query_indices=qi.tolist(),elapsed_s=time.perf_counter()-started,checks=rows,all_top10_sets_equal=all(r['set_equal'] for r in rows),sha256={str(root/'base.10M.fbin'):digest(root/'base.10M.fbin'),str(root/'query.10k.fbin'):digest(root/'query.10k.fbin'),args.gt:digest(args.gt)})
    Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='checks'}),flush=True)
    if not out['all_top10_sets_equal']: raise SystemExit(2)

if __name__=='__main__': main()
