"""Remote-only stronger residual PQ quality screen on exact existing IMI routes."""
import socket
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import argparse,json,time,os
import numpy as np
import faiss
p=argparse.ArgumentParser();p.add_argument('--queries',type=int,default=4);p.add_argument('--train',type=int,default=65536);p.add_argument('--confirmation',action='store_true');p.add_argument('--retrain-control',action='store_true');a=p.parse_args()
root=Path('/data/bigann1b-gate');out=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');out.mkdir(exist_ok=True)
faiss.omp_set_num_threads(6)
coarse=np.load(root/'imi-centers.npz')['centers'];norm=(coarse**2).sum(2);meta=np.load(root/'imi-layout.npz');counts,offsets=meta['counts'],meta['offsets'];q=np.memmap(root/'query.bin','u1','r',offset=8,shape=(10000,128));gt=np.memmap(root/'gt.bin','<u4','r',offset=8,shape=(10000,100))
record=np.dtype([('id','<u4'),('v','u1',128)]);files=[open(root/'imi-runs/cells.bin','rb'),open(Path.home()/'bigann1b-imi-runs/cells.bin','rb')]
models={};training=[]
starts=[np.cumsum(counts[d::2])-counts[d::2] for d in (0,1)]
stored=[np.memmap(folder/'residual-filter.bin','u1','r').reshape(-1,4) for folder in (root/'imi-runs',Path.home()/'bigann1b-imi-runs')]
for m,bits in ((8,4),(8,6),(16,3)):
 pq=faiss.ProductQuantizer(128,m,bits);key=f'pq{m}x{bits}';path=out/(key+'.faiss')
 if m==8 and bits==4:faiss.copy_array_to_vector(np.load(root/'residual-filter-subcenters.npy').ravel(),pq.centroids)
 elif path.exists():pq=faiss.read_ProductQuantizer(str(path))
 else:
  if not training:
   base=np.memmap(root/'base.bin','u1','r',offset=8,shape=(10**9,128));rng=np.random.default_rng(20261118);old=np.random.default_rng(129).choice(10**9,131072,replace=False);ids=np.setdiff1d(rng.choice(10**9,a.train+1000,replace=False),old)[:a.train];t=time.monotonic();x=base[ids].astype('f4');read_s=time.monotonic()-t
   for half in (0,1):
    part=x[:,half*64:(half+1)*64];index=faiss.IndexFlatL2(64);index.add(coarse[half]);_,ci=index.search(part.copy(),1);part-=coarse[half,ci[:,0]]
   np.save(out/'training_ids.npy',ids);training=[x];print('training_raw_read_seconds',read_s,flush=True)
  pq.cp.seed=20261118;pq.cp.niter=20;t=time.monotonic();pq.train(training[0]);elapsed=time.monotonic()-t;faiss.write_ProductQuantizer(pq,str(path));print('trained',key,elapsed,flush=True)
 models[key]=pq
if a.retrain_control:
 key='pq8x4_retrained';path=out/(key+'.faiss')
 if path.exists():control=faiss.read_ProductQuantizer(str(path))
 else:
  sample=np.load(out/'training_ids.npy');base=np.memmap(root/'base.bin','u1','r',offset=8,shape=(10**9,128));x=base[sample].astype('f4')
  for half in (0,1):
   part=x[:,half*64:(half+1)*64];index=faiss.IndexFlatL2(64);index.add(coarse[half]);_,ci=index.search(part.copy(),1);part-=coarse[half,ci[:,0]]
  control=faiss.ProductQuantizer(128,8,4);control.cp.seed=20261118;control.cp.niter=20;control.train(x);faiss.write_ProductQuantizer(control,str(path))
 models[key]=control
# Confirmation IDs lie outside original2000 tuning range, but appeared in older public benchmarks.
 universe=np.arange(2000,10000) if a.confirmation else np.arange(2000)
 queries=np.random.default_rng(20261118).permutation(universe)[:a.queries];rows=[]
 result_name='confirmation.json' if a.confirmation else 'results.json'
for qi in queries:
 z=q[qi].astype('f4');ds=[norm[j]-2*coarse[j]@z[j*64:j*64+64] for j in (0,1)];d=(ds[0][:,None]+ds[1][None,:]).ravel();cells=np.argpartition(d,316)[:317]
 allids=[];exact=[];addresses=[];approx={k:[] for k in models};reads=0;encode={k:0. for k in models};read_seconds=0
 for c in cells:
  n=int(counts[c]);t=time.monotonic();data=os.pread(files[c%2].fileno(),n*132,int(offsets[c])*4096);read_seconds+=time.monotonic()-t;reads+=len(data);records=np.frombuffer(data,dtype=record,count=n);v=records['v'].astype('f4');allids.append(records['id'].copy());exact.append(np.square(v-z).sum(1));center=np.concatenate((coarse[0,c//1024],coarse[1,c%1024]));residual=v-center;qr=(z-center).copy()
  addresses.append((int(c)%2)*(1<<50)+int(offsets[c])*4096+np.arange(n,dtype='int64')*132)
  for key,pq in models.items():
   t=time.monotonic();code=pq.compute_codes(residual);encode[key]+=time.monotonic()-t
   if key=='pq8x4':
    start=int(starts[c%2][c//2]);reference=stored[c%2][start:start+n]
    # CPU versus CUDA assignment can differ at exact ties; measure disagreement.
    row_disagreement=int(np.count_nonzero(np.any(code!=reference,axis=1)))
    if row_disagreement>max(2,n//1000):raise AssertionError(('resident code mismatch',int(c),row_disagreement,n))
   labels=np.unpackbits(code,axis=1,bitorder='little').reshape(n,pq.M,pq.nbits);labels=(labels*(1<<np.arange(pq.nbits))).sum(2)
   table=np.empty((pq.M,pq.ksub),dtype='f4');pq.compute_distance_table(faiss.swig_ptr(qr),faiss.swig_ptr(table));approx[key].append(table[np.arange(pq.M)[None,:],labels].sum(1))
 vi=np.concatenate(allids);ex=np.concatenate(exact);address=np.concatenate(addresses);row={'qid':int(qi),'routed_vectors':len(vi),'read_bytes':reads,'read_seconds':read_seconds,'encode_seconds':encode,'models':{},'raw_pages':{}}
 for key,parts in approx.items():
  score=np.concatenate(parts);metrics={};page_counts={}
  for k in (1000,2000,5000,10000,20000,50000):
   picked=np.argpartition(score,k-1)[:k];top=picked[np.argsort(ex[picked])[:10]];metrics[k]=float(np.isin(vi[top],gt[qi,:10]).sum()/10)
   selected_address=address[picked];pages=selected_address//4096;crossing=selected_address%4096+132>4096;page_counts[k]=int(len(np.unique(np.r_[pages,pages[crossing]+1])))
  row['models'][key]=metrics;row['raw_pages'][key]=page_counts
 rows.append(row);(out/result_name).write_text(json.dumps(dict(scope='full frozen IMI routed universe; public queries used in past experiments; on-the-fly codes, no full corpus resident claim',confirmation=a.confirmation,queries=rows),indent=2));print(json.dumps(row),flush=True)
