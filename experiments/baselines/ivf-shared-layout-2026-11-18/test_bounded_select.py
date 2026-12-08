from pathlib import Path
import socket,json,hashlib,gc,time
import numpy as np,cupy as cp
from bounded_select import BoundedWorkspace
from radix_select_preallocated import RadixWorkspace
assert socket.gethostname()=='kexin-server'
P=Path(__file__).parent;O=P/'resident6';rng=np.random.default_rng(619);rows=[];held=[]
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def check(label,a,k,keep=False):
 x=cp.asarray(a);w=BoundedWorkspace(len(a),k);w(x);cp.cuda.Device().synchronize();got=cp.asnumpy(w.out);ref=np.lexsort((np.arange(len(a)),a))[:k];assert np.array_equal(np.sort(got),np.sort(ref)),label
 b=RadixWorkspace(len(a),k);b(x);cp.cuda.Device().synchronize();assert np.array_equal(cp.asnumpy(b.out),got),label
 stream=cp.cuda.Stream(non_blocking=True)
 with stream:stream.begin_capture();w(x);graph=stream.end_capture()
 bt=[];wt=[]
 for f,target in ((lambda:b(x),bt),(lambda:graph.launch(stream),wt)):
  for rep in range(9):
   start=cp.cuda.Event();end=cp.cuda.Event()
   with stream:start.record();f();end.record()
   end.synchronize();target.append(float(cp.cuda.get_elapsed_time(start,end)))
 assert sha(cp.asnumpy(w.out))==sha(got)
 row=dict(label=label,n=len(a),k=k,score_sha256=sha(a),output_sha256=sha(got),cpu_lexsort_set_equal=True,baseline_order_equal=True,warm_graph_equal=True,workspace_bytes=w.bytes,score_plus_workspace_bytes=x.nbytes+w.bytes,baseline_warm_ms=bt,bounded_graph_ms=wt)
 rows.append(row);print(json.dumps(row),flush=True)
 if keep:held.append((x,w,stream,graph,sha(got)))
for n in (1,255,256,257,65537):
 for k in sorted(set((1,n,max(1,n//2)))):check('boundary_ties',rng.integers(0,5,n).astype('f4'),k)
for kind in ('random','all_equal','dense_ties'):
 a=(rng.random(8486331,dtype=np.float32) if kind=='random' else np.zeros(8486331,'f4') if kind=='all_equal' else rng.integers(0,100,8486331).astype('f4'))
 for k in (20000,60000):check(kind,a,k,keep=kind=='random')
# CPU ADC from canonical owned book and actual full 6-bit corpus. No old partial score artifact.
B=Path('/data/bigann1b-gate');layout=np.load(B/'imi-layout.npz');counts=layout['counts'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2)
books=np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16);assert sha(books)==json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256']
queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));maps=[np.memmap(O/f'full_pq8x6_file{d}.bin','u1','r').reshape(-1,6) for d in (0,1)]
for qi in (1793,2817):
 q=queries[qi].astype('f4');ds=[norm[h]-2*centers[h]@q[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])];a=np.empty(int(ends[-1]),'f4')
 for j,c in enumerate(cells):
  code=maps[c%2][starts[c%2][c//2]:starts[c%2][c//2]+counts[c]];coarse=np.r_[centers[0,c//1024],centers[1,c%1024]];qr=(q-coarse).reshape(8,16);table=((books-qr[:,None,:])**2).sum(2);s=np.zeros(len(code),'f4')
  for m in range(8):
   bit=m*6;byte=bit//8;shift=bit%8;v=code[:,byte].astype('u2')>>shift
   if shift+6>8:v|=code[:,byte+1].astype('u2')<<(8-shift)
   s+=table[m,v&63]
  a[ends[j]:ends[j+1]]=s
 np.save(O/f'bounded_actual6_scores_q{qi}.npy',a)
 for k in (20000,60000):check(f'actual6_cpu_adc_q{qi}',a,k,keep=True)
for rep in range(5):
 for x,w,stream,graph,h in held:
  graph.launch(stream);stream.synchronize();assert sha(cp.asnumpy(w.out))==h
obj=dict(rows=rows,repeated_sequence_passes=5,repeated_sequence_all_hashes_equal=True,canonical_book_sha256=sha(books),scope='Selection only; actual CPU ADC score arrays from full6 canonical codebook. Baseline ordinary warm launches vs bounded graph (not matched dispatch; see extra matched timing audit). No 8bit quality measurement.')
(O/'bounded_selection_tests.json').write_text(json.dumps(obj,indent=2))
