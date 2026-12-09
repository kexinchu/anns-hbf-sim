"""Stage A: frozen complete-cell geometry, packed offline inverse. Requires root freeze."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import ast,hashlib,json,socket,time,resource,argparse,shutil
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);directory=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(directory)
 finally:os.close(directory)
a=argparse.ArgumentParser();a.add_argument('--freeze',required=True);args=a.parse_args();freeze=Path(args.freeze);F=load(freeze)
assert F['authorized_construction'] is True and F['source_sha256'][Path(__file__).name]==sha(Path(__file__))
assert F['wall_seconds']==21600
required=[O/'geometry_native1917_preflight.json',O/'training1917_membership_v1/manifest.json',O/'native_training1917_v1/complete.json',O/'native_training1917_v1/independent_artifact_audit.json',R/'geometry_1b_q1793.py',O/'geometry_qualified16/cache_manifest.json',B/'imi-layout.npz',O/'validation2000_routes.npz']
assert set(map(str,required))<=set(F['input_sha256'])
assert {'build_geometry_native1917.py','run_geometry_construction.py'}<=set(F['source_sha256'])
for name,h in F['source_sha256'].items():assert sha(R/name)==h
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
for p,h in F['input_sha256'].items():assert sha(p)==h
pre=load(O/'geometry_native1917_preflight.json');m=load(O/'training1917_membership_v1/manifest.json')
assert pre['construction_raw_bytes']==103496331972
native=load(O/'native_training1917_v1/complete.json');independent=load(O/'native_training1917_v1/independent_artifact_audit.json')
assert native['complete'] and independent['complete'] and all(independent['checks'].values()) and independent['complete_sha256']==sha(O/'native_training1917_v1/complete.json')
assert F['independent_audit_sha256']==sha(O/'native_training1917_v1/independent_artifact_audit.json')
geo=R/'geometry_1b_q1793.py';assert sha(geo)=='a8b9d6a7f3b681ed092959b9bf6f221553630467b225d3da60b9ad9e6515e94a'
fn=next(n for n in ast.parse(geo.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='geometry');namespace=dict(np=np,LEAF=31)
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(geo),'exec'),namespace);geometry=namespace['geometry']
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];routes=np.load(O/'validation2000_routes.npz')
assert np.array_equal(routes['query_ids'],np.arange(2000));query_order=m['train_query_ids']+m['uniform64'];assert len(set(query_order))==1981
cells=np.unique(routes['probes'][query_order]).astype('<i4');sizes=counts[cells].astype('<i8');packed=np.r_[0,np.cumsum(sizes)].astype('<i8')
assert len(cells)==pre['cells'] and int(packed[-1])*4==pre['packed_inverse_bytes']
cache=load(O/'geometry_qualified16/cache_manifest.json');rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')]
rawstats={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in rawpaths}
assert rawstats==cache['contract']['raw_provenance'] and cache['contract']['layout_sha256']==sha(B/'imi-layout.npz')
assert cache['contract']['frozen_geometry_source_sha256']==sha(geo)
missing=[int(c) for c in cells if str(int(c)) not in cache['cells']]
assert sum(int(counts[c])*132 for c in missing)==pre['construction_raw_bytes']
D=O/'geometry_native1917_v1'/'construction';assert not D.exists() and shutil.disk_usage(O).free>32*1024**3;D.mkdir(parents=True)
np.savez(D/'index.npz',cells=cells,counts=sizes,packed_offsets=packed)
with (D/'index.npz').open('rb') as index_file:os.fsync(index_file.fileno())
contract=dict(freeze_sha256=sha(freeze),source_sha256=sha(Path(__file__)),geometry_source_sha256=sha(geo),geometry_ast_sha256=hashlib.sha256(ast.dump(fn,include_attributes=False).encode()).hexdigest(),index_sha256=sha(D/'index.npz'),raw_provenance=rawstats,query_membership_sha256=sha(O/'training1917_membership_v1/manifest.json'),preflight_sha256=sha(O/'geometry_native1917_preflight.json'),old_cache_manifest_sha256=sha(O/'geometry_qualified16/cache_manifest.json'),scope='Complete-cell base-only geometry; packed inverse offline only; no query selection/quality or physical code/raw rewrite')
atomic(D/'contract.json',contract);contract_hash=sha(D/'contract.json');start=time.monotonic();raw_bytes=0;import_bytes=0;geometry_s=read_s=write_s=validation_s=0.;dt=np.dtype([('id','<u4'),('v','u1',128)]);expected_packed=hashlib.sha256()
def io_stats():return {k:int(v) for k,v in (line.split(':') for line in Path('/proc/self/io').read_text().splitlines())}
io_start=io_stats()
with (D/'inverse.u32').open('w+b') as output,(D/'cells.jsonl').open('x') as journal:
 output.truncate(int(packed[-1])*4)
 pending=[]
 for j,c0 in enumerate(cells):
  c=int(c0);n=int(counts[c]);assert n*n*65025<2**63
  assert time.monotonic()-start<F['wall_seconds'] and sum(p.stat().st_size for p in D.iterdir() if p.is_file())<=32*1024**3
  t=time.monotonic();origin='cache' if str(c) in cache['cells'] else 'constructed'
  if origin=='cache':
   path=O/'geometry_qualified16/cell_cache'/f'cell{c}.npy';perm=np.load(path);entry=cache['cells'][str(c)]
   assert entry['count']==n and ah(perm)==entry['permutation_sha256'];import_bytes+=path.stat().st_size;read=time.monotonic()-t;geo_seconds=0.
  else:
   with rawpaths[c%2].open('rb') as f:f.seek(int(offsets[c])*4096);records=np.fromfile(f,dtype=dt,count=n)
   read=time.monotonic()-t;assert len(records)==n and len(np.unique(records['id']))==n and (records['id']<1000000000).all();raw_bytes+=n*132
   assert raw_bytes<=pre['construction_raw_bytes'],'Construction read cap exceeded'
   t=time.monotonic();perm=geometry(records['v'],records['id']);geo_seconds=time.monotonic()-t;del records
  t=time.monotonic();assert perm.dtype==np.dtype('int32') and perm.shape==(n,) and np.array_equal(np.sort(perm),np.arange(n,dtype='i4'))
  inv=np.empty(n,dtype='<i4');inv[perm]=np.arange(n,dtype='i4');assert np.array_equal(perm[inv],np.arange(n,dtype='i4'));validation=time.monotonic()-t
  fhash=ah(perm);ihash=ah(inv);t=time.monotonic();output.seek(int(packed[j])*4);payload=inv.tobytes();expected_packed.update(payload);written=output.write(payload);assert written==4*n;del payload;write=time.monotonic()-t
  row=dict(cell=c,count=n,packed_record_offset=int(packed[j]),origin=origin,forward_sha256=fhash,inverse_sha256=ihash,raw_record_bytes=0 if origin=='cache' else n*132,read_seconds=read,geometry_seconds=geo_seconds,validation_seconds=validation,write_seconds=write,contract_sha256=contract_hash)
  pending.append(json.dumps(row)+'\n');read_s+=read;geometry_s+=geo_seconds;validation_s+=validation;write_s+=write
  del perm,inv
  if (j+1)%64==0 or j+1==len(cells):
   output.flush();os.fsync(output.fileno());journal.writelines(pending);journal.flush();os.fsync(journal.fileno());pending.clear()
   atomic(D/'checkpoint.json',dict(committed_cells=j+1,committed_record_end=int(packed[j+1]),raw_bytes=raw_bytes))
  if (j+1)%4096==0:print('CELLS',j+1,flush=True)
assert raw_bytes==pre['construction_raw_bytes']
assert rawstats=={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in rawpaths}
assert sha(freeze)==contract['freeze_sha256'] and sha(Path(__file__))==contract['source_sha256']
packed_file_hash=sha(D/'inverse.u32');assert packed_file_hash==expected_packed.hexdigest()
assert load(D/'checkpoint.json')['committed_cells']==len(cells)
for p,h in F['input_sha256'].items():assert sha(p)==h
for name,h in F['source_sha256'].items():assert sha(R/name)==h
complete=dict(complete=True,cells=len(cells),vectors=int(packed[-1]),packed_inverse_bytes=(D/'inverse.u32').stat().st_size,inverse_file_sha256=packed_file_hash,index_sha256=sha(D/'index.npz'),journal_sha256=sha(D/'cells.jsonl'),contract_sha256=sha(D/'contract.json'),raw_record_bytes=raw_bytes,cached_permutation_read_bytes=import_bytes,read_seconds=read_s,geometry_seconds=geometry_s,validation_seconds=validation_s,write_seconds=write_s,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,io_start=io_start,io_end=io_stats(),scope=contract['scope'])
atomic(D/'complete.json',complete);print(json.dumps(complete),flush=True)
