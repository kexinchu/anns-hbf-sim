from pathlib import Path
import json,socket,hashlib
import numpy as np,cupy as cp
from tiled_select import TiledWorkspace
assert socket.gethostname()=='kexin-server';O=Path(__file__).parent/'resident6';rng=np.random.default_rng(917);rows=[]
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def setup(tile,k):
 w=TiledWorkspace(tile,k);w.candidates.fill(cp.inf);w.offset.fill(0);w.run_step();cp.cuda.Device().synchronize();stream=cp.cuda.Stream(non_blocking=True)
 with stream:stream.begin_capture();w.run_step();graph=stream.end_capture()
 return w,stream,graph
def run(a,owner,captured=True):
 w,stream,graph=owner;w.reset();cp.cuda.Stream.null.synchronize();times=[]
 for offset in range(0,len(a),w.tile):
  chunk=a[offset:offset+w.tile]
  with stream:
   w.candidates[w.k:].fill(cp.inf);w.candidates[w.k:w.k+len(chunk)].set(chunk,stream=stream);w.offset.fill(offset);start=cp.cuda.Event();end=cp.cuda.Event();start.record();graph.launch(stream) if captured else w.run_step();end.record()
  end.synchronize();times.append(float(cp.cuda.get_elapsed_time(start,end)))
 return cp.asnumpy(w.ids,stream=stream),times
def test(label,a,k,tile=1048576,repeats=2):
 owner=setup(tile,k);expected=np.sort(np.lexsort((np.arange(len(a)),a))[:k]);hs=[];timings=[];warm,_=run(a,owner,captured=False);assert np.array_equal(warm,expected),label
 for repeat in range(repeats):
  got,t=run(a,owner);assert np.array_equal(got,expected),label;hs.append(sha(got));timings.append(t)
 assert len(set(hs))==1
 row=dict(label=label,n=len(a),k=k,tile=tile,workspace_bytes=owner[0].bytes,selected_sha256=hs[0],scores_sha256=sha(a),cpu_lexsort_equal=True,warm_graph_equal=True,repeats=repeats,graph_tile_cuda_ms=timings);rows.append(row);print(json.dumps(row),flush=True)
 return owner,hs[0]
for n in (17,257,1025,3077):
 for k in (1,min(17,n)):
  for kind in ('random','ties','maxfinite'):
   a=rng.random(n,dtype=np.float32) if kind=='random' else rng.integers(0,4,n).astype('f4') if kind=='ties' else np.full(n,np.finfo('f4').max,'f4');test(kind,a,k,tile=257)
for kind in ('random_long','ties_long'):
 a=rng.random(17066768,dtype=np.float32) if kind=='random_long' else rng.integers(0,7,17066768).astype('f4');test(kind,a,60000)
# Worst-query actual canonical6B CPU ADC. Corpus and frozen validations remain read-only.
B=Path('/data/bigann1b-gate');layout=np.load(B/'imi-layout.npz');counts=layout['counts'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2);books=np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16);assert sha(books)==json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256'];queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));maps=[np.memmap(O/f'full_pq8x6_file{d}.bin','u1','r').reshape(-1,6) for d in (0,1)]
qi=111;q=queries[qi].astype('f4');ds=[norm[h]-2*centers[h]@q[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])];a=np.empty(int(ends[-1]),'f4')
for j,c in enumerate(cells):
 code=maps[c%2][starts[c%2][c//2]:starts[c%2][c//2]+counts[c]];coarse=np.r_[centers[0,c//1024],centers[1,c%1024]];qr=(q-coarse).reshape(8,16);table=((books-qr[:,None,:])**2).sum(2);s=np.zeros(len(code),'f4')
 for m in range(8):
  bit=m*6;byte=bit//8;shift=bit%8;v=code[:,byte].astype('u2')>>shift
  if shift+6>8:v|=code[:,byte+1].astype('u2')<<(8-shift)
  s+=table[m,v&63]
 a[ends[j]:ends[j+1]]=s
np.save(O/'tiled_actual6_scores_q111.npy',a)
held=[]
for k in (20000,60000):held.append((a,*test('actual6_cpu_adc_q111',a,k)))
# Independent retained owners replayed in alternating query/width sequence.
for repeat in range(3):
 for scores,owner,h in held:
  got,t=run(scores,owner);assert sha(got)==h
# Larger than all routed sizes, covers unconditional sum-largest-317 count bound.
a=np.full(66964403,3,dtype='f4');test('unconditional_route_bound_all_equal',a,60000,repeats=1)
(O/'tiled_selection_tests.json').write_text(json.dumps(dict(rows=rows,retained_graph_sequence_passes=3,all_sequence_hashes_equal=True,canonical_book_sha256=sha(books),scope='Exact streaming selection only; CPU ADC actual6B q111. No GPU ADC and no8bit quality.'),indent=2))
