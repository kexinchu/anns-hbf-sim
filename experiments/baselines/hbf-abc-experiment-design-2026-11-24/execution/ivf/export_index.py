"""GPU setup only: export existing cuVS index; raw base remains readonly in place."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
import cupy as cp
from cuvs.neighbors import ivf_pq
idx=ivf_pq.load(str(a.index/'index.bin'));centers=cp.asnumpy(cp.asarray(idx.centers_padded))[:,:512].copy();rotation=cp.asnumpy(cp.asarray(idx.rotation_matrix));assert np.array_equal(rotation,np.eye(512,dtype='f4'))
books=cp.asnumpy(cp.asarray(idx.pq_centers));sizes=np.load(a.index/'list_sizes.npy');M=books.shape[0];offsets=[];at=0
with (a.out/'payload.bin').open('wb') as f:
 for l,n in enumerate(sizes):
  n=int(n);cc=cp.asnumpy(cp.asarray(idx.list_data(l,n_rows=n)));ii=cp.asnumpy(cp.asarray(idx.list_indices(l,n_rows=n))).astype('<i8');assert cc.shape==(n,M)
  pad=(-at)%64;f.write(bytes(pad));at+=pad;co=at;data=np.ascontiguousarray(cc.T).tobytes();f.write(data);at+=len(data)
  pad=(-at)%64;f.write(bytes(pad));at+=pad;io=at;f.write(ii.tobytes());at+=ii.nbytes
  offsets.append([co,io,n]);
  if l%256==0:print('export',l,at,flush=True)
np.save(a.out/'centers.npy',centers);np.save(a.out/'books.npy',books);np.save(a.out/'directory.npy',np.array(offsets,dtype=np.int64))
meta=dict(N=int(sizes.sum()),D=512,M=M,lists=len(sizes),payload_bytes=at,source_index=str(a.index/'index.bin'),source_index_bytes=(a.index/'index.bin').stat().st_size,centers_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),books_sha256=hashlib.sha256(books.tobytes()).hexdigest(),rotation_identity=True,scope='Setup export of actual native IVF-PQ codes, transposed per list. No synthetic data; raw base is not copied.')
(a.out/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta))
