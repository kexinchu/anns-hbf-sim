"""Remote aggregate-only quality audit of post-timing native results."""
import socket
assert socket.gethostname().startswith('cloudsys')
import json,hashlib,argparse
from pathlib import Path
import numpy as np
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
parser=argparse.ArgumentParser()
parser.add_argument('--prefix',default='alpha04')
parser.add_argument('--probes',default='32,64')
args=parser.parse_args()
bp=Path('/home/kec23008/GC-ANNS/datasets/deep10m/base.10M.fbin')
shape=tuple(np.fromfile(bp,dtype='<u4',count=2))
x=np.memmap(bp,dtype='<f4',offset=8,mode='r',shape=shape)
qp=r/'rabitq_inputs/validation.fbin'
q=np.memmap(qp,dtype='<f4',offset=8,mode='r',shape=tuple(np.fromfile(qp,dtype='<u4',count=2)))
gt=np.load(r/'data/validation_gt.npz')['ids'][:,:10]
threshold=np.array([np.square(x[ids].astype(np.float64)-q[i].astype(np.float64)).sum(1).max() for i,ids in enumerate(gt)])
out={}
for p in map(int,args.probes.split(',')):
    path=r/f'native_ids_audit/{args.prefix}_p{p}_r0.u64bin'
    ids=np.fromfile(path,dtype='<u8',offset=16).reshape(tuple(np.fromfile(path,dtype='<u8',count=2)))
    assert ids.shape==gt.shape and ids.max()<len(x)
    assert all(len(np.unique(row))==10 for row in ids)
    strict=np.array([len(set(map(int,row))&set(map(int,g)))/10 for row,g in zip(ids,gt)])
    dist=np.array([np.square(x[row].astype(np.float64)-q[i].astype(np.float64)).sum(1) for i,row in enumerate(ids)])
    tie=(dist<=threshold[:,None]).sum(1)/10
    out[str(p)]={'strict_recall':float(strict.mean()),'threshold_recall':float(tie.mean()),
                 'strict_fraction_ge_09':float(np.mean(strict>=.9)),
                 'threshold_fraction_ge_09':float(np.mean(tie>=.9)),
                 'passes_both_strict_gates':bool(strict.mean()>=.95 and np.mean(strict>=.9)>=.9),
                 'passes_both_threshold_gates':bool(tie.mean()>=.95 and np.mean(tie>=.9)>=.9),
                 'result_hash':hashlib.sha256(path.read_bytes()).hexdigest()}
(r/f'native_ids_audit/{args.prefix}_quality_summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
