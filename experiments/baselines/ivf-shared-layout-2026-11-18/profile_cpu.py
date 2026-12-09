"""Native CPU IVF candidate generation and exact distance costs; run remotely."""
from pathlib import Path
import json,time,struct
import numpy as np
import faiss
R=Path(__file__).resolve().parent
D=R/'data'
index=faiss.read_index(str(D/'ivf4096_pq12.faiss'))
selection=json.loads((D/'selection.json').read_text())
index.nprobe=selection['nprobe'];width=selection['rerank']
trace=np.load(D/'validation_trace.npz');q=trace['queries'][:128]
base=Path(json.loads((D/'manifest.json').read_text())['base'])
with base.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.memmap(base,dtype='<f4',mode='r',offset=8,shape=(n,d))
rows=[]
for threads in (1,4,16):
 faiss.omp_set_num_threads(threads)
 for batch in (1,32):
  for repeat in range(4):
   searches=[];refines=[]
   for lo in range(0,len(q),batch):
    qq=np.ascontiguousarray(q[lo:lo+batch])
    t=time.perf_counter_ns();_,ids=index.search(qq,width);after=time.perf_counter_ns()
    dd=np.square(x[ids]-qq[:,None,:]).sum(axis=2)
    selected=np.take_along_axis(ids,np.argsort(dd,axis=1)[:,:10],axis=1)
    end=time.perf_counter_ns()
    searches.append((after-t)/1000);refines.append((end-after)/1000)
    assert np.all(np.sort(selected,axis=1)==np.sort(trace['results'][lo:lo+batch],axis=1))
   if repeat:rows.append(dict(threads=threads,batch=batch,repeat=repeat,queries=len(q),mean_search_batch_us=float(np.mean(searches)),p99_search_batch_us=float(np.percentile(searches,99)),mean_refine_batch_us=float(np.mean(refines)),scope='warm CPU raw-vector cache, no HBF; IVF producer and numpy exact-distance/selection costs'))
(R/'cpu_profile.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
