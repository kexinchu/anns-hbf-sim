import numpy as np,csv,json,hashlib
from pathlib import Path
r=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b/results');n=10004480
freq=np.zeros(n,np.float32)
for x in csv.DictReader(open(r/'train512.trace.csv')):
 if x['event']=='request_ready_enqueue':freq[int(x['node'])]+=1
score=freq.copy();nodes=np.flatnonzero(freq)
dt=np.dtype({'names':['raw','degree','edges'],'formats':[('f4',512),'u4',('u4',64)],'offsets':[0,2048,2052],'itemsize':2308})
g=np.memmap('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.bin',mode='r',dtype=dt,shape=(n,))
for b in range(0,len(nodes),4096):
 ids=nodes[b:b+4096];x=g[ids];mask=np.arange(64)[None,:]<x['degree'][:,None];edges=x['edges'][mask]
 weights=np.broadcast_to((0.1*freq[ids]/np.maximum(x['degree'],1))[:,None],mask.shape)[mask]
 np.add.at(score,edges,weights)
positive=np.flatnonzero(score);order=positive[np.lexsort((positive,-score[positive]))].astype(np.uint32);out=r/'train512.onehop.cacheids.u32';order.tofile(out)
m={'source_query_rows':[0,512],'test_information_used':False,'score':'training_visit_count + 0.1 * sum_neighbor(training_visit_count/degree)','ranked_pages':len(order),'original_visited_pages':len(nodes),'sha256':hashlib.sha256(order.tobytes()).hexdigest()};(r/'train512.onehop.cache_manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m))
