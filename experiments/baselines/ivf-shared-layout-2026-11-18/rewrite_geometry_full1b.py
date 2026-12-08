"""Full1B physical6B/raw co-rewrite. Source-only until independently frozen/authorized."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,ast,hashlib,json,resource,shutil,socket,time
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate');C=O/'geometry_native1917_v1/construction'
CAP=200_000_000_000;RESERVE=16*1024**3;HASH_BYTES=0
def sha(p):
 global HASH_BYTES
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while x:=f.read(8*1024**2):h.update(x);HASH_BYTES+=len(x)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def stat(paths):return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths}
def strongstat(paths):
 result={}
 for p in paths:
  s=p.stat();result[str(p)]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
 return result
ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);args=ap.parse_args();fp=Path(args.freeze);F=load(fp)
assert F['authorized_rewrite'] is True and F['wall_seconds']==21600
assert F['limits']==dict(cpu_threads=1,address_space_bytes=16*1024**3,rss_bytes=16*1024**3,artifact_bytes=CAP,disk_reserve_bytes=RESERVE)
fh=sha(fp);resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
sources={'rewrite_geometry_full1b.py','run_geometry_full1b.py','geometry_1b_q1793.py'}
assert sources==set(F['source_sha256'])
for n,h in F['source_sha256'].items():assert sha(R/n)==h
required=[B/'imi-layout.npz',C/'complete.json',C/'contract.json',C/'index.npz',C/'independent_audit_v1/summary.json',O/'full6_complete_audit.json']
assert set(map(str,required))<=set(F['input_sha256'])
for p,h in F['input_sha256'].items():assert sha(p)==h
ac=load(C/'complete.json');audit=load(C/'independent_audit_v1/summary.json')
assert ac['complete'] and audit['complete'] and audit['construction_complete_sha256']==sha(C/'complete.json')
assert all(audit[k] for k in ['all_cell_bijections_and_offsets','all_cell_forward_inverse_hashes','all_cache_matches'])
assert sha(C/'index.npz')==ac['index_sha256'] and sha(C/'contract.json')==ac['contract_sha256']
raw=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];codes=[O/f'full_pq8x6_file{d}.bin' for d in (0,1)]
observed=raw+codes+[C/'inverse.u32'];provenance=strongstat(observed)
assert sha(C/'inverse.u32')==ac['inverse_file_sha256']==audit['inverse_file_sha256']
idx=np.load(C/'index.npz');cached=idx['cells'];packed=idx['packed_offsets'];cache_index=np.full(1048576,-1,dtype='i4');cache_index[cached]=np.arange(len(cached),dtype='i4')
layout=np.load(B/'imi-layout.npz');counts=layout['counts'].astype('i8');offsets=layout['offsets'].astype('i8')
assert counts.shape==(1048576,) and counts.sum()==1000000000 and len(cached)==317586 and counts[cached].sum()==813115327
assert np.array_equal(idx['counts'],counts[cached]) and np.array_equal(packed,np.r_[0,np.cumsum(counts[cached])])
starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];globalstarts=np.r_[0,np.cumsum(counts)]
assert stat(raw)==load(C/'contract.json')['raw_provenance']
ca=load(O/'full6_complete_audit.json')
assert ca['sampled_cells']==256 and ca['sampled_vectors']>0 and ca['exact_parity'] is True and ca['immutable_sources_pass'] is True
assert set(ca['file_sha256'])=={p.name for p in codes}
for p in codes:assert sha(p)==ca['file_sha256'][p.name]
assert strongstat(observed)==provenance,'source identity changed during inverse/code hash verification'
extent=(counts*132+4095)//4096
for d in (0,1):
 assert np.array_equal(offsets[d::2],np.r_[0,np.cumsum(extent[d::2])[:-1]])
 assert int(extent[d::2].sum())*4096==raw[d].stat().st_size
 assert codes[d].stat().st_size==int(starts[d][-1])*6
sample=F['independent_samples'];assert sample['seed']==20261129
rng=np.random.default_rng(sample['seed']);missing=np.flatnonzero((cache_index<0)&(counts>0));existing=np.flatnonzero((cache_index>=0)&(counts>0))
assert sample['missing_cells']==list(map(int,rng.choice(missing,16,replace=False)))
assert sample['cached_cells']==list(map(int,rng.choice(existing,16,replace=False)))
assert len(set(sample['missing_cells']+sample['cached_cells']))==32
geo=R/'geometry_1b_q1793.py';assert sha(geo)=='a8b9d6a7f3b681ed092959b9bf6f221553630467b225d3da60b9ad9e6515e94a'
fn=next(n for n in ast.parse(geo.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='geometry');ns=dict(np=np,LEAF=31);exec(compile(ast.Module(body=[fn],type_ignores=[]),str(geo),'exec'),ns);geometry=ns['geometry']
D=O/'geometry_full1b_v1';assert not D.exists()
expected=sum(p.stat().st_size for p in raw)+6_000_000_000+4_000_000_000
assert shutil.disk_usage(O).free>=expected+RESERVE and expected<CAP
D.mkdir();atomic(D/'contract.json',dict(freeze_sha256=fh,input_sha256=F['input_sha256'],source_sha256=F['source_sha256'],raw_code_inverse_provenance=provenance,expected_output_payload_bytes=expected,independent_samples=sample,scope='Full1B physical base-only geometry code/raw co-rewrite; original IDs retained; inverse offline only; no query/GPU/bank fit'))
np.savez(D/'index.npz',counts=counts,raw_page_offsets=offsets,inverse_record_offsets=globalstarts,code_record_starts0=starts[0],code_record_starts1=starts[1])
with (D/'index.npz').open('rb') as f:os.fsync(f.fileno())
names=['raw_file0.bin','raw_file1.bin','codes6_file0.bin','codes6_file1.bin','inverse.u32'];outs=[(D/n).open('xb') for n in names];hashes=[hashlib.sha256() for _ in names]
inputs=[p.open('rb') for p in observed];dt=np.dtype([('id','<u4'),('v','u1',128)]);seen=np.zeros(1000000000,dtype='?')
start=time.monotonic();rawbytes=codebytes=invbytes=written=total=constructed=copied=0;pending=[]
def write(i,data):
 global written
 assert outs[i].write(data)==len(data);hashes[i].update(data);written+=len(data);assert written<=CAP
def io():return {k:int(v) for k,v in (s.split(':') for s in Path('/proc/self/io').read_text().splitlines())}
io_start=io()
with (D/'cells.jsonl').open('x') as journal:
 for c,n0 in enumerate(counts):
  n=int(n0);d=c%2;assert time.monotonic()-start<21600
  if c%64==0:assert shutil.disk_usage(D).free>=RESERVE and strongstat(observed)==provenance
  inputs[d].seek(int(offsets[c])*4096);records=np.fromfile(inputs[d],dt,n);assert len(records)==n;rawbytes+=n*132
  ids=records['id'];assert (ids<1000000000).all() and len(np.unique(ids))==n and not seen[ids].any();seen[ids]=True
  inputs[2+d].seek(int(starts[d][c//2])*6);code=np.fromfile(inputs[2+d],'u1',n*6).reshape(n,6);codebytes+=n*6
  j=int(cache_index[c])
  if j>=0:
   inputs[4].seek(int(packed[j])*4);inv=np.fromfile(inputs[4],'<i4',n);invbytes+=n*4;assert np.array_equal(np.sort(inv),np.arange(n,dtype='i4'));perm=np.empty(n,'i4');perm[inv]=np.arange(n,dtype='i4');copied+=n
  else:
   assert n*n*65025<2**63
   perm=geometry(records['v'],ids) if n else np.empty(0,'i4');assert np.array_equal(np.sort(perm),np.arange(n,dtype='i4'));inv=np.empty(n,'i4');inv[perm]=np.arange(n,dtype='i4');constructed+=n
  assert np.array_equal(perm[inv],np.arange(n,dtype='i4'))
  assert outs[d].tell()==int(offsets[c])*4096 and outs[2+d].tell()==int(starts[d][c//2])*6 and outs[4].tell()==int(globalstarts[c])*4
  reordered=records[perm];recode=code[perm]
  # Global original-ID uniqueness and inverse equality certify unchanged record membership.
  assert np.array_equal(reordered[inv],records) and np.array_equal(recode[inv],code)
  rawpayload=reordered.tobytes();codepayload=recode.tobytes();invpayload=inv.astype('<i4',copy=False).tobytes()
  write(d,rawpayload);padding=int(extent[c])*4096-n*132;assert 0<=padding<4096;write(d,bytes(padding));write(2+d,codepayload);write(4,invpayload)
  total+=n;pending.append(json.dumps(dict(cell=c,count=n,reused_inverse=j>=0,raw_offset=int(offsets[c])*4096,code_offset=int(starts[d][c//2])*6,inverse_offset=int(globalstarts[c])*4,forward_sha256=ah(perm),inverse_sha256=ah(inv),raw_record_sha256=hashlib.sha256(rawpayload).hexdigest(),code_sha256=hashlib.sha256(codepayload).hexdigest(),padding=padding))+'\n')
  del records,ids,code,perm,inv,reordered,recode,rawpayload,codepayload,invpayload
  if (c+1)%64==0 or c+1==len(counts):
   for f in outs:f.flush();os.fsync(f.fileno())
   journal.writelines(pending);journal.flush();os.fsync(journal.fileno());pending.clear()
   atomic(D/'checkpoint.json',dict(committed_cells=c+1,vectors=total,raw_record_bytes=rawbytes,code_bytes=codebytes,reused_inverse_bytes=invbytes,output_payload_bytes=written))
  if (c+1)%4096==0:print('CELLS',c+1,'VECTORS',total,flush=True)
for f in outs+inputs:f.close()
assert total==1000000000 and seen.all() and copied==813115327 and constructed==186884673
assert rawbytes==132000000000 and codebytes==6000000000 and written==expected
actual={name:sha(D/name) for name in names};assert all(actual[n]==h.hexdigest() for n,h in zip(names,hashes))
assert strongstat(observed)==provenance and sha(fp)==fh
for n,h in F['source_sha256'].items():assert sha(R/n)==h
for p,h in F['input_sha256'].items():assert sha(p)==h
assert sum(p.stat().st_size for p in D.iterdir() if p.is_file())<=CAP and shutil.disk_usage(D).free>=RESERVE
atomic(D/'complete.json',dict(complete=True,vectors=total,cells=len(counts),reused_geometry_vectors=copied,new_geometry_vectors=constructed,raw_record_read_bytes=rawbytes,code_read_bytes=codebytes,inverse_read_bytes=invbytes,hash_verification_read_bytes=HASH_BYTES,output_payload_bytes=written,output_sha256=actual,index_sha256=sha(D/'index.npz'),journal_sha256=sha(D/'cells.jsonl'),contract_sha256=sha(D/'contract.json'),all_original_ids_exact_once=True,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,process_io_start=io_start,process_io_end=io(),scope='Physical full1B rewrite complete; independent32cell audit and actual native parity still required. No query/GPU/bank fit.'))
print('COMPLETE',flush=True)
