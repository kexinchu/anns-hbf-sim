#!/usr/bin/env python3
"""Independent direct FP64 distance and frozen strict-recall validation."""
import argparse,csv,hashlib,json,struct
from pathlib import Path
import numpy as np

def read_matrix(path,dtype):
    with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(path,dtype=dtype,mode='r',offset=8,shape=(n,d))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--version',type=int,default=3);a=p.parse_args()
data=a.root.parent/'data';base=read_matrix(data/'base.fbin','<f4');q=read_matrix(data/'profile.fbin','<f4');truth=read_matrix(data/'profile.truth','<u4')
assert base.shape==(1000000,128) and q.shape==(32,128)
result={}
for method in ['starling','octopus']:
    prefix=a.root/'correctness'/f'{method}-profile-v{a.version}'
    ip=Path(str(prefix)+'_100_idx_uint32.bin');dp=Path(str(prefix)+'_100_dists_float.bin')
    ids=np.asarray(read_matrix(ip,'<u4'));distance=np.asarray(read_matrix(dp,'<f4'))
    assert ids.shape==distance.shape==(32,10) and np.all(ids<1000000)
    assert all(len(set(map(int,row)))==10 for row in ids)
    exact=np.empty((32,10),dtype='f8')
    for i in range(32):
        delta=np.asarray(base[ids[i]],dtype='f8')-np.asarray(q[i],dtype='f8')
        exact[i]=np.sum(delta*delta,axis=1,dtype='f8')
    assert np.array_equal(exact,distance.astype('f8')),(method,float(np.max(abs(exact-distance))))
    recall=sum(len(set(map(int,r))&set(map(int,t[:10]))) for r,t in zip(ids,truth))/320
    pristine=a.root/'correctness'/f'{method}-pristine'
    assert ip.read_bytes()==Path(str(pristine)+'_100_idx_uint32.bin').read_bytes()
    assert dp.read_bytes()==Path(str(pristine)+'_100_dists_float.bin').read_bytes()
    with Path(str(prefix)+'_L100.csv').open() as f:stats=list(csv.DictReader(f))
    with (a.root/'correctness'/f'{method}-timeline-v{a.version}_L100.csv').open() as f:events=list(csv.DictReader(f))
    for i,s in enumerate(stats):
        es=[e for e in events if int(e['query_local_id'])==i]
        assert len(es)==int(s['n_4k'])
        assert len(set(int(e['io_wave']) for e in es))==int(s['nonempty_io_batches'])
        for e in es:
            ts=[int(e[k]) for k in ['submit_begin_ns','submit_end_ns','compute_end_ns','wait_end_ns']]
            assert ts==sorted(ts)
    result[method]=dict(queries=32,returned_distances_validated=320,fp64_direct_difference_exact=True,
      recall_at_10=recall,ids_distances_equal_pristine=True,read_wave_timestamp_parity=True,
      output_ids_sha256=sha(ip),output_distances_sha256=sha(dp))
doc=dict(complete=True,script_sha256=sha(Path(__file__)),input_hashes={str(p):sha(p) for p in [data/'profile.fbin',data/'profile.truth',data/'manifest.json']},
      result=result,scope='Actual native 32-query correctness on HDD build host; no SSD performance or strongest-budget frontier claim.')
a.output.write_text(json.dumps(doc,indent=2)+'\n');print(json.dumps(doc,indent=2))
