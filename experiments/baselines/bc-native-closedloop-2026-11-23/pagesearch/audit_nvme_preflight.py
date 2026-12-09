#!/usr/bin/env python3
"""Direct FP64 recomputation of outputs generated on the NVMe host."""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
def matrix(path,dtype):
    with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(path,dtype=dtype,mode='r',offset=8,shape=(n,d))
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
base=matrix(a.data/'base.fbin','<f4');queries=matrix(a.data/'profile.fbin','<f4')
truth=matrix(a.data/'profile.truth','<u4');cases={}
for case in sorted(a.results.glob('pagesearch-preflight-*')):
    ids=matrix(case/'native_100_idx_uint32.bin','<u4')
    distance=matrix(case/'native_100_dists_float.bin','<f4')
    assert ids.shape==distance.shape==(32,10)
    exact=np.stack([np.sum((np.asarray(base[row],dtype='f8')-np.asarray(queries[i],dtype='f8'))**2,axis=1) for i,row in enumerate(ids)])
    assert np.array_equal(exact,distance.astype('f8')),case
    cases[case.name]={'returned_distances':int(ids.size),'fp64_exact':True,
      'strict_recall_at_10':sum(len(set(map(int,row))&set(map(int,gt[:10]))) for row,gt in zip(ids,truth))/320,
      'ids_sha256':hashlib.sha256((case/'native_100_idx_uint32.bin').read_bytes()).hexdigest()}
assert len(cases)==3
a.output.write_text(json.dumps({'complete':True,'cases':cases,'scope':'Direct FP64 validation of the three native NVMe diagnostic outputs; no formal performance claim.'},indent=2)+'\n')
print(a.output.read_text())
