from build_traces import *
with h5py.File(DATA/'sift-128-euclidean.hdf5','r') as f:queries=np.asarray(f['test'],dtype=np.float32)
metadata={}
for name in ['validation','holdout']:
 ids=np.load(ROOT/f'{name}_query_ids.npy')
 old=json.load(gzip.open(ROOT/f'{name}_causal.json.gz','rt'))
 target=ROOT/f'{name}_frontier.json.gz'
 started=time.perf_counter()
 with gzip.open(target.with_suffix('.tmp.gz'),'wt',compresslevel=1) as f:
  f.write('[')
  for j,qi in enumerate(ids):
   rec=trace(queries[qi],include_frontier=True);assert rec['demands']==old[j]['demands'];assert rec['answers']==old[j]['answers']
   extra={k:rec[k] for k in ['frontier_nodes','frontier_predictions']};extra['query_id']=int(qi)
   if j:f.write(',')
   json.dump(extra,f,separators=(',',':'))
   if (j+1)%128==0:print(name,j+1,flush=True)
  f.write(']')
 target.with_suffix('.tmp.gz').replace(target)
 metadata[name]=dict(queries=len(ids),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),seconds=time.perf_counter()-started)
 (ROOT/'frontier_metadata.json').write_text(json.dumps(metadata,indent=2))
