import pathlib,struct,json,numpy as np,hashlib
r=pathlib.Path('/home/kec23008/bc-native-closedloop-20261123');data=r/'data';probe=r/'pipeann/cloudsys01-probes'
def fbin(p):
 with p.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(p,dtype='<f4',offset=8,mode='r',shape=(n,d))
x=fbin(data/'base.fbin');q=fbin(data/'profile.fbin');out={}
for p in sorted(probe.glob('*/native.L100.jsonl')):
 rows=[json.loads(x) for x in p.read_text().splitlines()];assert len(rows)==32
 maxerr=0
 for i,row in enumerate(rows):
  assert row['query_row']==i and len(set(row['ids']))==10
  ds=x[row['ids']].astype('f8')-q[i].astype('f8');truth=np.sum(ds*ds,axis=1)
  error=float(np.max(np.abs(truth-np.asarray(row['distances']))));maxerr=max(maxerr,error)
  assert error==0,(p,i,error)
 out[p.parent.name]={'queries':len(rows),'max_fp64_distance_error':maxerr,'rows_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
assert len(out)==3
(probe/'FP64_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
