import socket
assert socket.gethostname()=='kexin-server'
import numpy as np,faiss,pathlib,json,time,hashlib,argparse,os
p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=1048576);a=p.parse_args()
r=pathlib.Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');base=pathlib.Path('/data/bigann1b-gate');faiss.omp_set_num_threads(6)
m=np.load(base/'imi-layout.npz');counts=m['counts'];offsets=m['offsets'];centers=np.load(base/'imi-centers.npz')['centers'];pq=faiss.read_ProductQuantizer(str(r/'pq8x6.faiss'));assert pq.code_size==6
src=[base/'imi-runs/cells.bin',pathlib.Path('/home/kexin/bigann1b-imi-runs/cells.bin')];raw=[np.memmap(f,'u1','r') for f in src];dt=np.dtype([('id','<u4'),('v','u1',128)])
starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
outs=[]
for d in (0,1):
 f=r/f'full_pq8x6_file{d}.bin';size=int(starts[d][-1])*6
 if not f.exists():
  with open(f,'wb') as h:h.truncate(size)
 assert f.stat().st_size==size;outs.append(np.memmap(f,'u1','r+',shape=(int(starts[d][-1]),6)))
manifest=r/'full_pq8x6_manifest.json'
if manifest.exists():state=json.loads(manifest.read_text())
else:
 state={'next_cell':0,'vectors_done':0,'elapsed_s':0,'codebook_sha256':hashlib.sha256((r/'pq8x6.faiss').read_bytes()).hexdigest(),'layout_sha256':hashlib.sha256((base/'imi-layout.npz').read_bytes()).hexdigest(),'centers_sha256':hashlib.sha256((base/'imi-centers.npz').read_bytes()).hexdigest(),'sources':[{'path':str(f),'bytes':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns,'first1MiB_sha256':hashlib.sha256(bytes(v[:1048576])).hexdigest()} for f,v in zip(src,raw)],'scope':'full corpus offline encoding; no GPU residency measurement; exact original IMI routing and implicit cell-local identities'}
assert state['codebook_sha256']==hashlib.sha256((r/'pq8x6.faiss').read_bytes()).hexdigest()
t0=time.monotonic();prev=state['elapsed_s'];start=state['next_cell']
for lo in range(start,min(a.limit,len(counts)),128):
 hi=min(lo+128,a.limit,len(counts));parts=[];cs=[]
 for c in range(lo,hi):
  n=int(counts[c]);off=int(offsets[c])*4096
  v=raw[c%2][off:off+n*132].view(dt)['v'].astype('f4');v[:,:64]-=centers[0,c//1024];v[:,64:]-=centers[1,c%1024];parts.append(v);cs.append(n)
 x=np.concatenate(parts);codes=pq.compute_codes(x);at=0
 for c,n in zip(range(lo,hi),cs):
  d=c%2;begin=int(starts[d][c//2]);outs[d][begin:begin+n]=codes[at:at+n];at+=n
 state['next_cell']=hi;state['vectors_done']+=len(x);state['elapsed_s']=prev+time.monotonic()-t0
 for v in outs:v.flush()
 tmp=manifest.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(manifest)
 if lo%1024==0:print(json.dumps(state),flush=True)
print('DONE',json.dumps(state),flush=True)
if state['next_cell']==len(counts):
 state['complete']=True;state['expected_vectors']=int(counts.sum());assert state['vectors_done']==state['expected_vectors']==1000000000
 tmp=r/'full_pq8x6_complete.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(r/'full_pq8x6_complete.json')
