import socket
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import numpy as np,faiss,json,hashlib
r=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');base=Path('/data/bigann1b-gate');s=json.loads((r/'full_pq8x6_complete.json').read_text());assert s['expected_vectors']==s['vectors_done']==1000000000
for src in s['sources']:
 p=Path(src['path']);assert p.stat().st_size==src['bytes'] and p.stat().st_mtime_ns==src['mtime_ns']
for name,key in [('imi-layout.npz','layout_sha256'),('imi-centers.npz','centers_sha256')]:assert hashlib.sha256((base/name).read_bytes()).hexdigest()==s[key]
assert hashlib.sha256((r/'pq8x6.faiss').read_bytes()).hexdigest()==s['codebook_sha256'];m=np.load(base/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];coarse=np.load(base/'imi-centers.npz')['centers'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];pq=faiss.read_ProductQuantizer(str(r/'pq8x6.faiss'));faiss.omp_set_num_threads(2);dt=np.dtype([('id','<u4'),('v','u1',128)]);raw=[np.memmap(z['path'],'u1','r') for z in s['sources']];files=[r/f'full_pq8x6_file{d}.bin' for d in (0,1)];codes=[np.memmap(p,'u1','r').reshape(-1,6) for p in files];checked=0
for c in np.random.default_rng(771).choice(len(counts),256,replace=False):
 n=int(counts[c]);off=int(offsets[c])*4096;v=raw[c%2][off:off+n*132].view(dt)['v'].astype('f4');v[:,:64]-=coarse[0,c//1024];v[:,64:]-=coarse[1,c%1024];expect=pq.compute_codes(v);begin=int(starts[c%2][c//2]);assert np.array_equal(expect,codes[c%2][begin:begin+n]);checked+=n
hashes={}
for p in files:
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(16*1024*1024),b''):h.update(chunk)
 hashes[p.name]=h.hexdigest()
report={'sampled_cells':256,'sampled_vectors':checked,'exact_parity':True,'immutable_sources_pass':True,'file_sha256':hashes};(r/'full6_complete_audit.json').write_text(json.dumps(report,indent=2));print(report)
