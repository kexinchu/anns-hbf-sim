"""Remote-only full-corpus single-copy physical layouts, ten 384B vectors/page."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
labels=np.load(a.data/'base_labels.npy');n=len(labels);d=96
base=np.memmap(a.base,dtype='<f4',mode='r',offset=8,shape=(n,d))
seed=20261118

def save(name,order):
 assert len(order)==n and np.all(np.sort(order)==np.arange(n))
 ranks=np.empty(n,dtype=np.int64);ranks[order]=np.arange(n)
 pages=(ranks//10).astype(np.int32)
 np.save(a.output/(name+'.npy'),pages)
 return {'name':name,'pages':int(pages.max()+1),'vectors':n,'sha256':hashlib.sha256(pages.tobytes()).hexdigest()}
report=[save('natural',np.arange(n)),save('random',np.random.default_rng(seed).permutation(n))]
report.append(save('ivf_packed',np.argsort(labels,kind='stable')))
# Fixed random projections are structural baselines, never fit on validation/test.
rng=np.random.default_rng(seed);projection=rng.normal(size=d).astype(np.float32)
coordinate=np.empty(n,dtype=np.float32)
for start in range(0,n,100000):coordinate[start:start+100000]=base[start:start+100000]@projection
report.append(save('ivf_projection',np.lexsort((coordinate,labels))))
(a.output/'manifest.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
