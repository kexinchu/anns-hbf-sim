import pathlib,sys,json,numpy as np,time,statistics
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_search_packed import Store
from block_pq import PQ,search
root=pathlib.Path('/tmp/anns-cagra-closure-20261202');out=root/'block-pq'
def read(n):
 r=np.memmap('/home/kec23008/quake/data/sift/'+n,dtype='int32',mode='r');return r.reshape(-1,int(r[0])+1)[:,1:]
x=read('sift_base.fvecs').view('float32');qs=read('sift_query.fvecs').view('float32');gt=read('sift_groundtruth.ivecs');g=np.load(root/'sift-pilot/results/graph.npy');o=np.load(root/'block-packed/order.npy');codes=np.load(out/'codes.npy');cent=np.load(out/'centroids.npy');pq=PQ(codes,cent);qids=np.arange(128)*10000//128
stores={'natural':Store(x,g,np.arange(len(g),dtype=np.int32)),'reordered':Store(x,g,o)};variants=[('natural',0),('reordered',0),('reordered',1),('reordered',2),('reordered',5)];records=[]
def run(name,k,beam,ids,split):
 for qi in ids:
  t=time.perf_counter();v=search(stores[name],pq,qs[qi],beam,k);v.pop('trace');v.update(query=int(qi),variant=f'{name}-k{k}',beam=beam,k=k,layout=name,split=split,recall=len(set(v['answer'])&set(gt[qi,:10]))/10,cpu_wall_seconds=time.perf_counter()-t);records.append(v)
for name,k in variants:
 for b in [32,64,128,256,512,1024]:
  run(name,k,b,qids[:32],'development');(out/'records.json').write_text(json.dumps(records));print(name,k,b,flush=True)
selected=[]
for target in [.95,.99]:
 for name,k in variants:
  opts=[]
  for b in [32,64,128,256,512,1024]:
   a=[v for v in records if v['variant']==f'{name}-k{k}' and v['beam']==b and v['split']=='development']
   if statistics.mean(v['recall'] for v in a)>=target and not any(v['truncated'] for v in a):opts.append((statistics.mean(v['rounds'] for v in a),b))
  if opts:
   cost,b=min(opts);selected.append(dict(target=target,variant=f'{name}-k{k}',layout=name,k=k,beam=b,development_rounds=cost))
(out/'selection.json').write_text(json.dumps(selected,indent=2))
for name,k,b in sorted({(v['layout'],v['k'],v['beam']) for v in selected}):
 run(name,k,b,qids[32:],'validation');(out/'records.json').write_text(json.dumps(records));print('validation',name,k,b,flush=True)
(out/'done').write_text('done\n')
