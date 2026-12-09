import sys,pathlib,json,hashlib,time
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_search_packed import Store,search,layout
root=pathlib.Path('/tmp/anns-cagra-closure-20261202');out=root/'block-packed';out.mkdir(exist_ok=False)
def read(name):
 r=np.memmap('/home/kec23008/quake/data/sift/'+name,dtype='int32',mode='r');d=int(r[0]);return r.reshape(-1,d+1)[:,1:]
x=np.ascontiguousarray(read('sift_base.fvecs').view('float32'));qs=read('sift_query.fvecs').view('float32');gt=read('sift_groundtruth.ivecs')
g=np.load(root/'sift-pilot/results/graph.npy');order=layout(g);np.save(out/'order.npy',order)
assert np.array_equal(np.sort(order),np.arange(len(g)))
inv=np.empty(len(g),np.int32);inv[order]=np.arange(len(g))
manifest={'graph_sha256':hashlib.sha256(g.tobytes()).hexdigest(),'order_sha256':hashlib.sha256(order.tobytes()).hexdigest(),'graph_edges_unchanged':True,'no_query_layout':True,'hardware_timing':False}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
qids=np.arange(128)*10000//128;records=[]
for name,o in [('natural',np.arange(len(g),dtype=np.int32)),('reordered',order)]:
 s=Store(x,g,o)
 for block in [False,True]:
  for beam in [16,32,64,128,256]:
   for j,qid in enumerate(qids):
    r=search(s,qs[qid],beam,block);r.pop('trace');r.update(variant=name+('-fullblock' if block else '-node'),beam=beam,query=int(qid),split='development' if j<32 else 'validation',recall=len(set(r['answer'])&set(gt[qid,:10]))/10)
    records.append(r)
   (out/'records.json').write_text(json.dumps(records))
   print(name,block,beam,len(records),flush=True)
(out/'done').write_text('complete\n')
