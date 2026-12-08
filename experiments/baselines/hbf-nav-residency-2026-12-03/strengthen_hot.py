import socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent/'rankings';z=np.load(P/'train_paths.npz');N=10004480;freq=np.bincount(z['ids'],minlength=N);rank=np.fromfile(P/'frequency_onehop.u32','u4');pos=np.full(N,N,'i4');pos[rank]=np.arange(len(rank),dtype='i4');ids=np.flatnonzero(freq);strong=ids[np.lexsort((ids,pos[ids],-freq[ids]))].astype('u4');strong.tofile(P/'frequency_tie_onehop.u32');out=[]
for C in [16384,65536,262144,1048576]:
 strong[:C].tofile(P/f'hot1hop_C{C}.u32');cached=np.zeros(N,bool);cached[strong[:C]]=True;m=np.bincount(z['query_ids'],weights=~cached[z['ids']],minlength=4096);out.append(dict(capacity=C,training_batch_max_miss_sum=float(m.reshape(-1,128).max(axis=1).sum()),total_misses=float(m.sum())))
(P/'strong_hot.json').write_text(json.dumps(dict(rule='primary training visit frequency; ties use established one-hop extension, then node ID',rows=out),indent=2));print(out)
