from pathlib import Path
import json,struct,numpy as np
p=Path(__file__).parent;e=p/'export-pq128';meta=json.loads((e/'manifest.json').read_text());M=meta['M'];directory=np.load(e/'directory.npy');book=np.load(e/'books.npy');centers=np.load(e/'centers.npy');payload=np.memmap(e/'payload.bin',dtype='u1',mode='r');labels=np.load('/home/kec23008/hbf-architecture-minimal-2026-11-24/a/shared/pq64/labels.npy',mmap_mode='r');q=np.memmap('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin',dtype='f4',offset=8,shape=(10000,512));rows=[]
def score(query,idx):
 l=int(labels[idx]);co,io,n=map(int,directory[l]);ids=np.asarray(payload[io:io+n*8]).view(np.int64);at=np.flatnonzero(ids==idx);assert len(at)==1;codes=payload[co+np.arange(M)*n+at[0]];res=(query.astype('f8')-centers[l].astype('f8')).reshape(M,512//M);v=np.square(res.astype('f8')-book[np.arange(M),:,codes].astype('f8')).sum();return float(v)
for mode in ('L3','P3'):
 for rep in range(3):
  for lo in range(4608,4736,32):
   a=np.load(p/'native-formal-v1'/mode/f'answers_r{rep}_q{lo}.npz');b=np.load(p/'native-quality4096'/f'answers_r0_q{lo}.npz')
   for j,(x,y) in enumerate(zip(a['candidates'],b['candidates'])):
    left=sorted(int(v) for v in set(x)-set(y));right=sorted(int(v) for v in set(y)-set(x))
    if left or right:
     ls=[score(q[lo+j],i) for i in left];rs=[score(q[lo+j],i) for i in right];rows.append(dict(mode=mode,rep=rep,query=lo+j,formal_only=left,quality_only=right,formal_only_fp64_adc=ls,quality_only_fp64_adc=rs,max_symmetric_score_spread=max(ls+rs)-min(ls+rs)))
(p/'native_formal_candidate_boundary_audit.json').write_text(json.dumps(dict(rows=rows,scope='CPU FP64 query-center-codeword squared distances for changed native R2048 boundary IDs. All final IDs/distances remain bitwise equal.'),indent=2));print(json.dumps(rows,indent=2))
