"""Complete-only Stage-A CPU audit with a predeclared16-cell raw recomputation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import ast,socket,json,hashlib,time,resource,signal
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3));resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.alarm(1800)
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate');D=O/'geometry_native1917_v1/construction'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(p):return json.loads(p.read_text())
start=time.monotonic();terminal=load(O/'geometry_native1917_watchdog_v1/terminal.json');assert terminal['complete'] and terminal['returncode']==0 and terminal['reason'] is None
sample_path=O/'geometry_native1917_audit_sample_v1.json';assert sha(sample_path)=='0ca31f304e40f0caa9939c1f8d16462c302ab47abf592f2fc91b83d4bda2eb44';frozen_sample=load(sample_path)
for p,h in frozen_sample['inputs'].items():assert sha(p)==h
complete=load(D/'complete.json');assert complete['complete'];contract=load(D/'contract.json')
inverse_stat=(D/'inverse.u32').stat()
assert contract['freeze_sha256']=='837da265f6962b3bf310ac4273c92679ec28094a05abf24dcedb238c83f0c267'
for file,key in [('contract.json','contract_sha256'),('index.npz','index_sha256'),('cells.jsonl','journal_sha256'),('inverse.u32','inverse_file_sha256')]:assert sha(D/file)==complete[key]
assert sha(R/'build_geometry_native1917.py')==contract['source_sha256']=='c77afcf5f084ed98bbf14657264f22701c4f5ee194d0fda5b76f41be1615959b'
membership=load(O/'training1917_membership_v1/manifest.json');assert sha(O/'training1917_membership_v1/manifest.json')==contract['query_membership_sha256']
routes=np.load(O/'validation2000_routes.npz');layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets']
cache=load(O/'geometry_qualified16/cache_manifest.json');assert sha(O/'geometry_qualified16/cache_manifest.json')==contract['old_cache_manifest_sha256']
assert sha(B/'imi-layout.npz')==cache['contract']['layout_sha256'] and np.array_equal(routes['query_ids'],np.arange(2000))
cells=np.unique(routes['probes'][membership['train_query_ids']+membership['uniform64']]).astype('<i4');sizes=counts[cells].astype('<i8');packed=np.r_[0,np.cumsum(sizes)].astype('<i8')
index=np.load(D/'index.npz');assert np.array_equal(index['cells'],cells) and np.array_equal(index['counts'],sizes) and np.array_equal(index['packed_offsets'],packed)
assert complete['cells']==len(cells) and complete['vectors']==int(packed[-1]) and complete['packed_inverse_bytes']==int(packed[-1])*4
assert (D/'inverse.u32').stat().st_size==int(packed[-1])*4
checkpoint=load(D/'checkpoint.json');assert checkpoint['committed_cells']==len(cells) and checkpoint['committed_record_end']==int(packed[-1])
missing=np.array([int(c) for c in cells if str(int(c)) not in cache['cells']],dtype='<i4')
assert sum(int(counts[c])*132 for c in missing)==checkpoint['raw_bytes']==complete['raw_record_bytes']==103496331972
# Rule frozen in source before Stage-A results: uniform16 missing cells, no alternate draw.
sample=np.random.default_rng(20261128).choice(missing,16,replace=False)
sample_bytes=sum(int(counts[c])*132 for c in sample);assert sample_bytes<=1024**3,'Fixed sample exceeds cap; preserve and do not resample'
assert sample.tolist()==frozen_sample['sampled_cells'] and sample_bytes==frozen_sample['sample_raw_bytes'] and len(missing)==frozen_sample['missing_cells']
A=D/'independent_audit_v1';assert not A.exists();A.mkdir()
plan=dict(source_sha256=sha(__file__),sample_seed=20261128,sampled_cells=sample.tolist(),sample_raw_bytes=sample_bytes,complete_sha256=sha(D/'complete.json'),scope='Frozen uniform16 new cells; no performance-based choice or resampling')
(A/'sample_manifest.json').write_text(json.dumps(plan,indent=2))
rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')]
def rawstats():return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in rawpaths}
assert rawstats()==contract['raw_provenance']==cache['contract']['raw_provenance']
geo=R/'geometry_1b_q1793.py';assert sha(geo)==contract['geometry_source_sha256']=='a8b9d6a7f3b681ed092959b9bf6f221553630467b225d3da60b9ad9e6515e94a'
fn=next(n for n in ast.parse(geo.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='geometry');assert hashlib.sha256(ast.dump(fn,include_attributes=False).encode()).hexdigest()==contract['geometry_ast_sha256']
ns=dict(np=np,LEAF=31);exec(compile(ast.Module(body=[fn],type_ignores=[]),str(geo),'exec'),ns)
inverse=np.memmap(D/'inverse.u32',dtype='<i4',mode='r',shape=(int(packed[-1]),));sample_set=set(map(int,sample));sample_results=[];cached=constructed=0;read_bytes=0;import_bytes=0
dt=np.dtype([('id','<u4'),('v','u1',128)])
with (D/'cells.jsonl').open() as journal:
 for j,c0 in enumerate(cells):
  row=json.loads(next(journal));c=int(c0);n=int(counts[c]);assert row['cell']==c and row['count']==n and row['packed_record_offset']==int(packed[j]) and row['contract_sha256']==complete['contract_sha256']
  inv=np.asarray(inverse[int(packed[j]):int(packed[j+1])]);assert ah(inv)==row['inverse_sha256'] and np.array_equal(np.sort(inv),np.arange(n,dtype='i4'))
  perm=np.empty(n,dtype='i4');perm[inv]=np.arange(n,dtype='i4');assert np.array_equal(inv[perm],np.arange(n,dtype='i4')) and ah(perm)==row['forward_sha256']
  if str(c) in cache['cells']:
   assert row['origin']=='cache' and row['raw_record_bytes']==0;oldpath=O/'geometry_qualified16/cell_cache'/f'cell{c}.npy';old=np.load(oldpath)
   assert cache['cells'][str(c)]['count']==n and ah(old)==cache['cells'][str(c)]['permutation_sha256']==row['forward_sha256'] and np.array_equal(old,perm);cached+=1;import_bytes+=oldpath.stat().st_size
  else:
   assert row['origin']=='constructed' and row['raw_record_bytes']==132*n;constructed+=1
  if c in sample_set:
   with rawpaths[c%2].open('rb') as f:f.seek(int(offsets[c])*4096);records=np.fromfile(f,dtype=dt,count=n)
   assert len(records)==n and len(np.unique(records['id']))==n and (records['id']<1000000000).all();again=ns['geometry'](records['v'],records['id']);assert np.array_equal(again,perm)
   read_bytes+=132*n;sample_results.append(dict(cell=c,records=n,geometry_sha256=ah(again),exact_match=True));del records,again
  del inv,perm
 assert not journal.read().strip()
assert read_bytes==sample_bytes and len(sample_results)==16 and import_bytes==complete['cached_permutation_read_bytes']
assert rawstats()==contract['raw_provenance'] and sha(__file__)==plan['source_sha256'] and sha(D/'complete.json')==plan['complete_sha256']
assert sha(D/'index.npz')==complete['index_sha256'] and sha(D/'cells.jsonl')==complete['journal_sha256']
assert (D/'inverse.u32').stat().st_size==inverse_stat.st_size and (D/'inverse.u32').stat().st_mtime_ns==inverse_stat.st_mtime_ns
result=dict(complete=True,source_sha256=plan['source_sha256'],construction_complete_sha256=plan['complete_sha256'],inverse_file_sha256=complete['inverse_file_sha256'],cells=len(cells),vectors=int(packed[-1]),cached_cells=cached,constructed_cells=constructed,all_cell_bijections_and_offsets=True,all_cell_forward_inverse_hashes=True,all_cache_matches=True,sample=sample_results,sample_raw_bytes=read_bytes,elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='CPU-only completed construction audit. Only16 fixed new cells recomputed from raw; not a full raw rebuild or physical co-rewrite. No query vectors, candidate selection, CUDA, quality or service evaluation.')
with (A/'summary.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2),flush=True)
