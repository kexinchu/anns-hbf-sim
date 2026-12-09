from pathlib import Path
import json,struct,numpy as np
p=Path(__file__).parent;e=p/'export-pq128';meta=json.loads((e/'manifest.json').read_text());M=meta['M'];directory=np.load(e/'directory.npy');book=np.load(e/'books.npy');centers=np.load(e/'centers.npy');payload=np.memmap(e/'payload.bin',dtype='u1',mode='r');labels=np.load('/home/kec23008/hbf-architecture-minimal-2026-11-24/a/shared/pq64/labels.npy',mmap_mode='r');q=np.memmap('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin',dtype='f4',offset=8,shape=(10000,512));rows=[]
def score(query,idx):
 l=int(labels[idx]);co,io,n=map(int,directory[l]);ids=np.asarray(payload[io:io+n*8]).view(np.int64);at=np.flatnonzero(ids==idx);assert len(at)==1;codes=payload[co+np.arange(M)*n+at[0]];res=(query-centers[l]).reshape(M,512//M);v=np.square(res.astype('f8')-book[np.arange(M),:,codes].astype('f8')).sum();return float(v)
for lo in range(0,512,32):
 a=np.load(p/'tune-A-512'/f'answers_r0_q{lo}.npz');b=np.load(p/'tune-native512'/f'answers_r0_q{lo}.npz')
 for j,(x,y) in enumerate(zip(a['candidates'],b['candidates'])):
  left=sorted(int(v) for v in set(x)-set(y));right=sorted(int(v) for v in set(y)-set(x))
  if left or right:
   ls=[score(q[lo+j],i) for i in left];rs=[score(q[lo+j],i) for i in right];rows.append(dict(query=lo+j,custom_only=left,native_only=right,custom_only_fp64_adc=ls,native_only_fp64_adc=rs,max_symmetric_score_spread=max(ls+rs)-min(ls+rs)))
(p/'native_candidate_boundary_audit.json').write_text(json.dumps(dict(rows=rows,scope='CPU FP64 reconstructed-code distances of differing R2048-boundary IDs; independent of GPU selection timing'),indent=2));print(json.dumps(rows,indent=2))
