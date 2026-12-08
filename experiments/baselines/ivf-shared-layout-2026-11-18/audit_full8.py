from pathlib import Path
import socket,time,json,hashlib,mmap
import numpy as np,faiss
assert socket.gethostname()=='kexin-server'
R=Path('resident8');B=Path('/data/bigann1b-gate');P=Path('resident6/pq8bit');start=time.monotonic();faiss.omp_set_num_threads(4)
s=json.loads((R/'full_pq8x8_complete.json').read_text());assert s['complete'] and s['vectors_done']==s['expected_vectors']==1000000000
for p,key in [(B/'imi-layout.npz','layout_sha256'),(B/'imi-centers.npz','centers_sha256'),(P/'pq8x8.faiss','codebook_sha256')]:assert hashlib.sha256(p.read_bytes()).hexdigest()==s[key]
pq_owner=faiss.read_ProductQuantizer(str(P/'pq8x8.faiss'));book=faiss.vector_to_array(pq_owner.centroids).copy();assert hashlib.sha256(book.tobytes()).hexdigest()==s['canonical_centroid_sha256'];assert np.array_equal(book,np.load(P/'centroids_canonical.npy').ravel())
raw=[]
for src in s['sources']:
 p=Path(src['path']);assert p.stat().st_size==src['bytes'] and p.stat().st_mtime_ns==src['mtime_ns'];v=np.memmap(p,'u1','r');assert hashlib.sha256(v[:1048576]).hexdigest()==src['first1MiB_sha256'];raw.append(v)
m=np.load(B/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];paths=[R/f'full_pq8x8_file{d}.bin' for d in (0,1)];codes=[]
for d,p in enumerate(paths):assert p.stat().st_size==int(starts[d][-1])*8;codes.append(np.memmap(p,'u1','r').reshape(-1,8))
dt=np.dtype([('id','<u4'),('v','u1',128)]);cells=np.random.default_rng(771).choice(len(counts),256,replace=False);checked=0
for c0 in cells:
 c=int(c0);n=int(counts[c]);d=c%2
 for lo in range(0,n,65536):
  hi=min(lo+65536,n);off=int(offsets[c])*4096+lo*132;x=raw[d][off:off+(hi-lo)*132].view(dt)['v'].astype('f4');x[:,:64]-=centers[0,c//1024];x[:,64:]-=centers[1,c%1024];expected=pq_owner.compute_codes(x);pos=int(starts[d][c//2])+lo;assert np.array_equal(expected,codes[d][pos:pos+hi-lo]);checked+=hi-lo
 for v in raw:v._mmap.madvise(mmap.MADV_DONTNEED)
hashes={}
for p in paths:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 hashes[p.name]=h.hexdigest()
o=dict(sampled_cells=256,sample_seed=771,sampled_vectors=checked,exact_parity=True,immutable_sources_pass=True,canonical_centroid_sha256=s['canonical_centroid_sha256'],file_sha256=hashes,elapsed_s=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
tmp=R/'full8_complete_audit.tmp';tmp.write_text(json.dumps(o,indent=2));tmp.replace(R/'full8_complete_audit.json');print(json.dumps(o),flush=True)
