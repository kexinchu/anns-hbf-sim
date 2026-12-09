import socket
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import numpy as np,faiss,json,time,hashlib,os,mmap,resource
R=Path('resident8');R.mkdir(exist_ok=True);B=Path('/data/bigann1b-gate');P=Path('resident6/pq8bit');faiss.omp_set_num_threads(4)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def io():
 return {k:int(v) for k,v in (s.split(':') for s in Path('/proc/self/io').read_text().splitlines())}
m=np.load(B/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
pq=faiss.read_ProductQuantizer(str(P/'pq8x8.faiss'));assert pq.code_size==8
book=faiss.vector_to_array(pq.centroids).reshape(8,256,16).copy();canonical=np.load(P/'centroids_canonical.npy');assert np.array_equal(book,canonical)
train=json.loads((P/'training_manifest.json').read_text());assert hashlib.sha256(book.tobytes()).hexdigest()==train['codebook_sha256']
sources=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];raw=[np.memmap(p,'u1','r') for p in sources];dt=np.dtype([('id','<u4'),('v','u1',128)])
files=[R/f'full_pq8x8_file{d}.bin' for d in (0,1)];assert not any(p.exists() for p in files),'Do not overwrite partial/existing builds'
outs=[open(p,'xb',buffering=1024*1024) for p in files]
limit=262144;x=np.empty((limit,128),'f4');segments=[];used=0;t0=time.monotonic();baseio=io()
state=dict(complete=False,expected_vectors=int(counts.sum()),vectors_done=0,next_cell=0,within_cell=0,threads=4,max_chunk_vectors=limit,codebook_path=str((P/'pq8x8.faiss').resolve()),codebook_sha256=sha(P/'pq8x8.faiss'),canonical_centroid_sha256=train['codebook_sha256'],layout_sha256=sha(B/'imi-layout.npz'),centers_sha256=sha(B/'imi-centers.npz'),source_sha256=sha(__file__),training_manifest=train,sources=[dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,first1MiB_sha256=hashlib.sha256(v[:1048576]).hexdigest()) for p,v in zip(sources,raw)],scope='Frozen PQ8x8 full1B offline build; unchanged IMI; no training/query/confirmation/GPU use; output cell records contiguous without page padding')
def checkpoint():
 state['elapsed_s']=time.monotonic()-t0;state['io']={k:v-baseio[k] for k,v in io().items()};state['max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 tmp=R/'full_pq8x8_manifest.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(R/'full_pq8x8_manifest.json')
def flush_chunk():
 global used,segments
 if not used:return
 code=pq.compute_codes(x[:used]);at=0
 for c,local,n in segments:
  d=c%2;expected=(int(starts[d][c//2])+local)*8;assert outs[d].tell()==expected
  outs[d].write(code[at:at+n].tobytes());at+=n
 state['vectors_done']+=used
 for f in outs:f.flush()
 for v in raw:v._mmap.madvise(mmap.MADV_DONTNEED)
 used=0;segments=[];checkpoint()
 if state['vectors_done']%(limit*32)==0:print(json.dumps({k:state[k] for k in ('vectors_done','elapsed_s','max_rss_kib','io')}),flush=True)
for c,n0 in enumerate(counts):
 n=int(n0);local=0
 while local<n:
  take=min(n-local,limit-used);off=int(offsets[c])*4096+local*132
  x[used:used+take]=raw[c%2][off:off+take*132].view(dt)['v'];x[used:used+take,:64]-=centers[0,c//1024];x[used:used+take,64:]-=centers[1,c%1024]
  segments.append((c,local,take));used+=take;local+=take;state['next_cell']=c;state['within_cell']=local
  if used==limit:flush_chunk()
 state['next_cell']=c+1;state['within_cell']=0
flush_chunk()
for d,f in enumerate(outs):f.flush();os.fsync(f.fileno());f.close();assert files[d].stat().st_size==int(starts[d][-1])*8
assert state['vectors_done']==state['expected_vectors']==1000000000
state['complete']=True;checkpoint();tmp=R/'full_pq8x8_complete.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(R/'full_pq8x8_complete.json');print('COMPLETE',json.dumps(state),flush=True)
