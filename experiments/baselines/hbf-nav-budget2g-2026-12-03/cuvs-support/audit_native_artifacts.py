"""Remote CPU audit of immutable exported native graph/PQ artifacts."""
import argparse,hashlib,json,socket,struct
from pathlib import Path
import numpy as np
assert socket.gethostname().split('.')[0]=='cloudsys01'
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
meta=json.loads((a.directory/'build.json').read_text());assert meta['complete']
out=a.directory/'artifact_manifest.json';assert not out.exists()
records=[]
for path in sorted(a.directory.glob('*.matrix')):
 with path.open('rb') as f:shape=struct.unpack('<QQQ',f.read(24))
 rows,cols,itemsize=shape;assert path.stat().st_size==24+rows*cols*itemsize
 if path.name=='graph.matrix':
  assert (rows,cols,itemsize)==(meta['rows'],meta['degree'],4)
  x=np.memmap(path,dtype='<u4',mode='r',offset=24,shape=(rows,cols))
  for lo in range(0,rows,65536):assert np.all(x[lo:lo+65536]<rows),('invalid graph ID',lo)
 elif path.name=='codes.matrix':assert rows==meta['rows'] and cols==meta['pq_dim']+4 and itemsize==1
 elif path.name=='vq.matrix':assert (rows,cols,itemsize)==(meta['vq_centers'],512,2)
 elif path.name=='pq.matrix':assert (rows,cols,itemsize)==(256,512//meta['pq_dim'],2)
 else:raise ValueError(path)
 if path.name in ('vq.matrix','pq.matrix'):assert np.isfinite(np.memmap(path,dtype='<f2',mode='r',offset=24,shape=(rows,cols))).all()
 digest=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(64<<20),b''):digest.update(block)
 records.append(dict(path=str(path),shape=list(shape),bytes=path.stat().st_size,sha256=digest.hexdigest()))
assert len(records)==(1 if meta['phase']=='graph' else 3)
result=dict(complete=True,build=meta,artifacts=records,scope='file size/type/finite books/full graph ID range/hash; not recall or HBF latency')
out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
