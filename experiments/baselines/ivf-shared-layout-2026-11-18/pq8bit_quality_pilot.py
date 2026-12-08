"""Standard stronger-precision control: same frozen residuals and128validationqueries."""
from pathlib import Path
import numpy as np,faiss,json,time,hashlib,socket
assert socket.gethostname()=='kexin-server'
B=Path('/data/bigann1b-gate');R=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');O=R/'pq8bit';O.mkdir(exist_ok=True);faiss.omp_set_num_threads(4);start=time.monotonic()
x=np.load(R/'hierarchical/train_parents.npz')['residual'];sample=np.load(R/'training_ids.npy');path=O/'pq8x8.faiss'
if path.exists():pq=faiss.read_ProductQuantizer(str(path))
else:
 pq=faiss.ProductQuantizer(128,8,8);pq.cp.seed=20261118;pq.cp.niter=20;pq.train(np.ascontiguousarray(x));faiss.write_ProductQuantizer(pq,str(path))
book=faiss.vector_to_array(pq.centroids).reshape(8,256,16).copy();np.save(O/'centroids_canonical.npy',book);(O/'training_manifest.json').write_text(json.dumps(dict(method='ordinaryPQ8x8,strongerprecisioncontrol',sample_ids_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),sample_residual_sha256=hashlib.sha256(x.tobytes()).hexdigest(),codebook_sha256=hashlib.sha256(book.tobytes()).hexdigest(),samples=len(x),seed=20261118,niter=20,training_seconds=time.monotonic()-start,query_training=False,full_corpus_built=False,raw_R_grid=[2000,5000,10000,20000],quality_gate=dict(mean_recall=.95,fraction_recall_ge90=.9)),indent=2));del x
coarse=np.load(B/'imi-centers.npz')['centers'];norm=(coarse**2).sum(2);m=np.load(B/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];folders=[B/'imi-runs',Path('/home/kexin/bigann1b-imi-runs')];raw=[np.memmap(f/'cells.bin','u1','r') for f in folders];codes4=[np.memmap(f/'residual-filter.bin','u1','r').reshape(-1,4) for f in folders];codes6=[np.memmap(R/f'full_pq8x6_file{d}.bin','u1','r').reshape(-1,6) for d in (0,1)];rec=np.dtype([('id','<u4'),('v','u1',128)]);parent=np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16).copy();flat=np.load(R/'pq8x6_centroids_canonical.npy').copy();q=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(10000,100))
qids=np.array([r['qid'] for r in json.loads((R/'results.json').read_text())['queries']],dtype='i8');assert len(qids)==128 and np.array_equal(qids,np.random.default_rng(20261118).permutation(np.arange(2000))[:128]);rows=[]
if (O/'validation128.json').exists():rows=json.loads((O/'validation128.json').read_text())['queries']
done={r['qid'] for r in rows}
def top(s,k):
 k=min(k,len(s));th=np.partition(s,k-1)[k-1];return np.r_[np.flatnonzero(s<th),np.flatnonzero(s==th)[:k-np.count_nonzero(s<th)]]
for qi0 in qids:
 qi=int(qi0)
 if qi in done:continue
 t=time.monotonic();query=q[qi].astype('f4');ds=[norm[h]-2*coarse[h]@query[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])];n=int(ends[-1]);residual=np.empty((n,128),'f4');vi=np.empty(n,'u4');exact=np.empty(n,'i4');scores={key:np.zeros(n,'f4') for key in ('pq4','pq6','pq8')}
 for j,c0 in enumerate(cells):
  c=int(c0);lo,hi=int(ends[j]),int(ends[j+1]);off=int(offsets[c])*4096;rr=raw[c%2][off:off+int(counts[c])*132].view(rec);v=rr['v'].astype('f4');center=np.r_[coarse[0,c//1024],coarse[1,c%1024]];residual[lo:hi]=v-center;vi[lo:hi]=rr['id'];exact[lo:hi]=((v-query)**2).sum(1).astype('i4');begin=int(starts[c%2][c//2]);four=codes4[c%2][begin:begin+len(rr)];six=codes6[c%2][begin:begin+len(rr)];qr=(query-center).reshape(8,16);wt=((parent-qr[:,None,:])**2).sum(2);ft=((flat-qr[:,None,:])**2).sum(2)
  for sub in range(8):
   scores['pq4'][lo:hi]+=wt[sub,(four[:,sub//2]>>(4*(sub%2)))&15];bit=sub*6;byte=bit//8;shift=bit%8;lab=six[:,byte].astype('u2')>>shift
   if shift+6>8:lab|=six[:,byte+1].astype('u2')<<(8-shift)
   scores['pq6'][lo:hi]+=ft[sub,lab&63]
 et=time.monotonic();eight=pq.compute_codes(residual);encode=time.monotonic()-et
 for j,c0 in enumerate(cells):
  c=int(c0);lo,hi=int(ends[j]),int(ends[j+1]);qr=(query-np.r_[coarse[0,c//1024],coarse[1,c%1024]]).reshape(8,16);table=((book-qr[:,None,:])**2).sum(2)
  for sub in range(8):scores['pq8'][lo:hi]+=table[sub,eight[lo:hi,sub]]
 def recall(ix):
  chosen=ix[np.lexsort((vi[ix],exact[ix]))[:10]];return float(np.isin(vi[chosen],gt[qi,:10]).mean())
 row=dict(qid=qi,routed_vectors=n,routing_ceiling=float(np.isin(gt[qi,:10],vi).mean()),models={key:{str(k):recall(top(s,k)) for k in (2000,5000,10000,20000)} for key,s in scores.items()},weak60k=recall(top(scores['pq4'],60000)),encoding_seconds=encode,seconds=time.monotonic()-t);rows.append(row);tmp=O/'validation128.tmp';tmp.write_text(json.dumps(dict(scope='128preexistingvalidationqueries; fullfrozen317cellroutes;on-the-fly8Bencoding;no1B8Bfile/residency measured',queries=rows),indent=2));tmp.replace(O/'validation128.json');print(json.dumps(row),flush=True)
print('COMPLETE',flush=True)
