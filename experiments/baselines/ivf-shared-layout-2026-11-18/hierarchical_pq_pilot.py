"""Existing hierarchical/product-residual quantization control, no full-corpus build."""
from pathlib import Path
import numpy as np,faiss,json,time,hashlib,socket,mmap
assert socket.gethostname()=='kexin-server'
B=Path('/data/bigann1b-gate');R=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');O=R/'hierarchical';O.mkdir(exist_ok=True);faiss.omp_set_num_threads(4)
coarse=np.load(B/'imi-centers.npz')['centers'];norm=(coarse**2).sum(2);m=np.load(B/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];folders=[B/'imi-runs',Path('/home/kexin/bigann1b-imi-runs')];raw=[np.memmap(f/'cells.bin','u1','r') for f in folders];codes4=[np.memmap(f/'residual-filter.bin','u1','r').reshape(-1,4) for f in folders];codes6=[np.memmap(R/f'full_pq8x6_file{d}.bin','u1','r').reshape(-1,6) for d in (0,1)];rec=np.dtype([('id','<u4'),('v','u1',128)]);parent=np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16).copy();flat=np.load(R/'pq8x6_centroids_canonical.npy').copy();q=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(10000,100))
def labels(p):return np.stack([(p[:,j//2]>>(4*(j%2)))&15 for j in range(8)],axis=1)
def records(c):return raw[c%2][int(offsets[c])*4096:int(offsets[c])*4096+int(counts[c])*132].view(rec)
for mm in raw+codes4:mm._mmap.madvise(mmap.MADV_RANDOM)
sample=np.load(R/'training_ids.npy');assert len(sample)==65536
if not (O/'train_parents.npz').exists():
 base=np.memmap(B/'base.bin','u1','r',offset=8,shape=(10**9,128));base._mmap.madvise(mmap.MADV_RANDOM);print("TRAIN_SAMPLE_READ",flush=True);v=base[sample].astype('f4');nearest=[]
 for half in (0,1):
  idx=faiss.IndexFlatL2(64);idx.add(coarse[half]);_,ci=idx.search(np.ascontiguousarray(v[:,half*64:half*64+64]),4);nearest.append(ci)
 print("TRAIN_PARENT_LOOKUP",flush=True);cell=nearest[0][:,0]*1024+nearest[1][:,0];pc=np.empty((len(sample),4),'u1');found=np.zeros(len(sample),bool)
 from concurrent.futures import ThreadPoolExecutor
 order=np.argsort(cell,kind='stable');sorted_cells=cell[order];unique,begin,number=np.unique(sorted_cells,return_index=True,return_counts=True)
 def lookup_group(item):
  c,start,num=item;c=int(c);wanted=order[int(start):int(start+num)];rr=records(c);loc=np.searchsorted(rr['id'],sample[wanted].astype(np.uint32));ok=loc<len(rr);ok[ok]&=rr['id'][loc[ok]]==sample[wanted][ok];ix=wanted[ok];return ix,np.array(codes4[c%2][int(starts[c%2][c//2])+loc[ok]],copy=True)
 with ThreadPoolExecutor(max_workers=8) as pool:
  for progress,(ix,codes) in enumerate(pool.map(lookup_group,zip(unique,begin,number))):
   pc[ix]=codes;found[ix]=True
   if progress%4096==0:print('PARENT_GROUPS',progress,len(unique),int(found.sum()),flush=True)
 print('TRAIN_PARENT_MATCH',int(found.sum()),flush=True)
 for i in np.flatnonzero(~found):
  for a in nearest[0][i]:
   for b in nearest[1][i]:
    c=int(a*1024+b);rr=records(c);loc=np.searchsorted(rr['id'],np.uint32(sample[i]))
    if loc<len(rr) and rr['id'][loc]==sample[i]:pc[i]=codes4[c%2][int(starts[c%2][c//2])+loc];cell[i]=c;found[i]=True;break
   if found[i]:break
 assert found.all(),int((~found).sum())
 x=v-np.concatenate((coarse[0,cell//1024],coarse[1,cell%1024]),axis=1);np.savez_compressed(O/'train_parents.npz',residual=x,parent_codes=pc,cells=cell,ids=sample)
z=np.load(O/'train_parents.npz');x=z['residual'];pl=labels(z['parent_codes']);assert np.array_equal(z['ids'],sample)
if (O/'children.npy').exists():children=np.load(O/'children.npy')
else:
 children=np.empty((8,16,4,16),'f4');pop=[]
 for sub in range(8):
  for par in range(16):
   values=np.ascontiguousarray(x[pl[:,sub]==par,sub*16:sub*16+16]-parent[sub,par]);assert len(values)>=4
   km=faiss.Kmeans(16,4,niter=20,nredo=1,seed=20261118+sub*16+par,min_points_per_centroid=1,max_points_per_centroid=100000);km.train(values);children[sub,par]=km.centroids.copy()+parent[sub,par];pop.append(len(values))
 np.save(O/'children.npy',children);(O/'training_manifest.json').write_text(json.dumps(dict(method='Existing conditional hierarchical PQ: original stored4bitparent plus2bitchild',sample_ids_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),parent_sha256=hashlib.sha256(parent.tobytes()).hexdigest(),child_sha256=hashlib.sha256(children.tobytes()).hexdigest(),samples=len(sample),train_parent_source='exact original stored4B codes, all65536 matched by originalID within IMI cell',parent_population_min=min(pop),parent_population_max=max(pop),query_training=False,code_bytes_per_vector=6,full_corpus_built=False,seed=20261118,niter=20),indent=2))
for mm in raw+codes4:mm._mmap.madvise(mmap.MADV_NORMAL)
indices=[]
for sub in range(8):
 row=[]
 for par in range(16):idx=faiss.IndexFlatL2(16);idx.add(children[sub,par]);row.append(idx)
 indices.append(row)
print('TRAINED',flush=True)
query_ids=np.array([r['qid'] for r in json.loads((R/'results.json').read_text())['queries']],dtype='i8');assert len(query_ids)==128 and np.array_equal(query_ids,np.random.default_rng(20261118).permutation(np.arange(2000))[:128]);rows=[]
if (O/'validation128.json').exists():rows=json.loads((O/'validation128.json').read_text())['queries']
done={r['qid'] for r in rows}
def top(s,k):
 k=min(k,len(s));th=np.partition(s,k-1)[k-1];return np.r_[np.flatnonzero(s<th),np.flatnonzero(s==th)[:k-np.count_nonzero(s<th)]]
for qi0 in query_ids:
 qi=int(qi0)
 if qi in done:continue
 starttime=time.monotonic();query=q[qi].astype('f4');ds=[norm[h]-2*coarse[h]@query[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])];n=int(ends[-1]);residual=np.empty((n,128),'f4');pcode=np.empty((n,4),'u1');vi=np.empty(n,'u4');exact=np.empty(n,'i4');weak=np.empty(n,'f4');strongflat=np.empty(n,'f4');hier=np.zeros(n,'f4')
 for j,c0 in enumerate(cells):
  c=int(c0);lo,hi=int(ends[j]),int(ends[j+1]);rr=records(c);v=rr['v'].astype('f4');center=np.r_[coarse[0,c//1024],coarse[1,c%1024]];residual[lo:hi]=v-center;vi[lo:hi]=rr['id'];exact[lo:hi]=((v-query)**2).sum(1).astype('i4');begin=int(starts[c%2][c//2]);pcode[lo:hi]=codes4[c%2][begin:begin+len(rr)];six=codes6[c%2][begin:begin+len(rr)];qr=(query-center).reshape(8,16);wt=((parent-qr[:,None,:])**2).sum(2);ft=((flat-qr[:,None,:])**2).sum(2);weak[lo:hi]=0;strongflat[lo:hi]=0
  for sub in range(8):
   pa=(pcode[lo:hi,sub//2]>>(4*(sub%2)))&15;weak[lo:hi]+=wt[sub,pa];bit=sub*6;byte=bit//8;shift=bit%8;lab=six[:,byte].astype('u2')>>shift
   if shift+6>8:lab|=six[:,byte+1].astype('u2')<<(8-shift)
   strongflat[lo:hi]+=ft[sub,lab&63]
 plabel=labels(pcode);child=np.empty((n,8),'u1')
 for sub in range(8):
  for par in range(16):
   ix=np.flatnonzero(plabel[:,sub]==par)
   if len(ix):_,lab=indices[sub][par].search(np.ascontiguousarray(residual[ix,sub*16:sub*16+16]),1);child[ix,sub]=lab[:,0]
 packed_child=np.zeros((n,2),'u1')
 for sub in range(8):packed_child[:,sub//4]|=child[:,sub]<<(2*(sub%4))
 assert all(np.array_equal((packed_child[:,sub//4]>>(2*(sub%4)))&3,child[:,sub]) for sub in range(8))
 # Original parent bytes are read-only inputs, never recomputed or modified.
 for j,c0 in enumerate(cells):
  c=int(c0);lo,hi=int(ends[j]),int(ends[j+1]);qr=(query-np.r_[coarse[0,c//1024],coarse[1,c%1024]]).reshape(8,16);ht=((children-qr[:,None,None,:])**2).sum(3)
  for sub in range(8):hier[lo:hi]+=ht[sub,plabel[lo:hi,sub],child[lo:hi,sub]]
 def recall(ix):
  chosen=ix[np.lexsort((vi[ix],exact[ix]))[:10]];return float(np.isin(vi[chosen],gt[qi,:10]).mean())
 row=dict(qid=qi,routed_vectors=n,routing_ceiling=float(np.isin(gt[qi,:10],vi).mean()),weak={},flat6={},dense_hier6={},cascade={},seconds=0)
 for width in (10000,20000,30000):row['flat6'][str(width)]=recall(top(strongflat,width));row['dense_hier6'][str(width)]=recall(top(hier,width))
 for W in (60000,100000,200000):
  wi=top(weak,W);row['weak'][str(W)]=dict(exact_recall=recall(wi),membership_ceiling=float(np.isin(gt[qi,:10],vi[wi]).mean()),actual_width=len(wi));row['cascade'][str(W)]={str(k):recall(wi[top(hier[wi],k)]) for k in (10000,20000,30000)}
 row['seconds']=time.monotonic()-starttime;rows.append(row);obj=dict(scope='128 preexistingvalidationqueries only,full317cell universe;exactstored4Bparent preserved;2Bconditionalchild onthefly;no1Bchildfile/residency claim',queries=rows);tmp=O/'validation128.tmp';tmp.write_text(json.dumps(obj,indent=2));tmp.replace(O/'validation128.json');print(json.dumps(row),flush=True)
print('COMPLETE',flush=True)
