"""SOURCE ONLY full7B encoding of already-audited physical geometry raw order.
No training, query, GPU, raw rewrite, old-output mutation or resume.
"""
import os
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,resource,shutil,socket,time
from pathlib import Path
import numpy as np
import faiss
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident7';G=R/'resident6/geometry_full1b_v1';B=Path('/data/bigann1b-gate');D=O/'geometry_codes_v1';CHUNK=262144;hashbytes=0

def sha(p):
 global hashbytes
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while v:=f.read(8*1024**2):h.update(v);hashbytes+=len(v)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def strongstat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);args=ap.parse_args();fp=Path(args.freeze);F=load(fp);fh=sha(fp)
assert F['authorized_build7'] is True and F['wall_seconds']==21600 and F['threads']==4 and F['memory_bytes']==4*1024**3 and F['output_bytes']==8_000_000_000 and F['disk_reserve_bytes']==16*1024**3
resource.setrlimit(resource.RLIMIT_AS,(F['memory_bytes'],F['memory_bytes']));faiss.omp_set_num_threads(4);assert faiss.__version__==F['faiss_version']=='1.15.0'
assert set(F['sources'])=={'build_geometry_pq7.py','run_geometry_pq7.py','audit_geometry_pq7.py'}
for n,h in F['sources'].items():assert sha(R/n)==h
AW=R/'resident6/geometry_full1b_audit_wrapper_v1'
required=[G/'complete.json',G/'contract.json',G/'index.npz',G/'independent_audit_v1/summary.json',R/'resident6/geometry_full1b_watchdog_v1/terminal.json',B/'imi-centers.npz',B/'imi-layout.npz',O/'codec_pilot_v1/complete.json',O/'codec_pilot_v1/pq8x7.faiss',O/'codec_pilot_v1/centroids_canonical.npy',AW/'certificate.json',AW/'terminal.json',AW/'before.json']
assert set(map(str,required))==set(F['inputs'])
for p,h in F['inputs'].items():assert sha(p)==h
pcomplete=load(G/'complete.json');paudit=load(G/'independent_audit_v1/summary.json');pt=load(R/'resident6/geometry_full1b_watchdog_v1/terminal.json')
assert pcomplete['complete'] and paudit['complete'] and pt['complete'] and pt['returncode']==0 and pt['reason'] is None
assert paudit['rewrite_complete_sha256']==sha(G/'complete.json')==pt['bindings']['complete_sha256']
assert all(paudit[k] for k in ('global_output_hashes_verified','all_cell_inverse_bijections_offsets','all_cached_inverse_matches','all_padding_zero')) and len(paudit['sample_replays'])==32
assert sha(G/'index.npz')==pcomplete['index_sha256'] and sha(G/'contract.json')==pcomplete['contract_sha256']
pilot=load(O/'codec_pilot_v1/complete.json');assert pilot['complete'] and all(pilot['checks'].values()) and pilot['code_bytes_per_vector']==7
pq=faiss.read_ProductQuantizer(str(O/'codec_pilot_v1/pq8x7.faiss'));book=faiss.vector_to_array(pq.centroids).reshape(8,128,16).copy();canonical=np.load(O/'codec_pilot_v1/centroids_canonical.npy')
assert pq.code_size==7 and pq.M==8 and pq.nbits==7 and np.array_equal(book,canonical) and np.isfinite(book).all()
assert ah(book)==pilot['canonical_content_sha256']=='a19d738445db188189a7195ee7b23f6fa3484ff2565977802ebe145a1f8c48c7'
assert sha(O/'codec_pilot_v1/pq8x7.faiss')==pilot['pq_file_sha256'] and sha(O/'codec_pilot_v1/centroids_canonical.npy')==pilot['canonical_file_sha256']
idx=np.load(G/'index.npz');counts=idx['counts'];offsets=idx['raw_page_offsets'];starts=[idx['code_record_starts0'],idx['code_record_starts1']];centers=np.load(B/'imi-centers.npz')['centers'];layout=np.load(B/'imi-layout.npz')
assert np.array_equal(counts,layout['counts']) and np.array_equal(offsets,layout['offsets']) and counts.shape==(1048576,) and int(counts.sum())==1000000000
assert centers.shape==(2,1024,64) and centers.dtype==np.float32 and np.isfinite(centers).all()
for d in (0,1):assert np.array_equal(starts[d],np.r_[0,np.cumsum(counts[d::2])])
raw=[G/f'raw_file{d}.bin' for d in (0,1)];rawstats={str(p):strongstat(p) for p in raw}
cert=load(AW/'certificate.json');at=load(AW/'terminal.json');before=load(AW/'before.json')
assert cert['complete'] is True and cert['returncode']==0 and cert['before_after_equal'] is True
assert at['complete'] is True and at['returncode']==0 and at['reason'] is None and sha(AW/'terminal.json')==cert['wrapper_terminal_sha256']
assert sha(AW/'before.json')==cert['before_snapshot_sha256'] and before['strongstats']==cert['output_stats']
assert before['complete_sha256']==cert['rewrite_complete_sha256']==sha(G/'complete.json') and before['output_sha256']==cert['output_sha256']==pcomplete['output_sha256']
assert before['wrapper_freeze_sha256']==cert['wrapper_freeze_sha256']==at['wrapper_freeze_sha256'] and before['audit_freeze_sha256']==cert['audit_freeze_sha256']==paudit['audit_freeze_sha256']
assert cert['audit_summary_sha256']==sha(G/'independent_audit_v1/summary.json') and cert['auditor_source_sha256']==paudit['source_sha256']
assert {str(G/n):strongstat(G/n) for n in pcomplete['output_sha256']}==cert['output_stats']
sample=F['independent_samples'];assert sample['seed']==20261130 and sample['cells']==list(map(int,np.random.default_rng(20261130).choice(np.flatnonzero(counts>0),256,replace=False)))
assert sum(int(counts[c])*132 for c in sample['cells'])<=4*1024**3,'Fixed sample cap exceeded; stop, do not resample'
assert not D.exists() and shutil.disk_usage(O).free>=7_000_000_000+F['disk_reserve_bytes'];D.mkdir()
atomic(D/'contract.json',dict(freeze_sha256=fh,source_sha256=F['sources'],input_sha256=F['inputs'],physical_complete_sha256=sha(G/'complete.json'),physical_audit_sha256=sha(G/'independent_audit_v1/summary.json'),physical_certificate_sha256=sha(AW/'certificate.json'),input_integrity_scope='Audited full-output hashes plus trusted-filesystem inode/device/size/mtime/ctime certificate; no redundant fullraw input rehash. All5 outputs checked initially, actual raw2 checked throughout and terminal.',raw_provenance=rawstats,codebook_content_sha256=ah(book),code_bytes=7,threads=4,max_chunk_vectors=CHUNK,independent_samples=sample,scope='7B codes in existing full geometry raw record order, original IDs remain in unchanged raw files; no query/training/GPU/raw rewrite'))
np.savez(D/'index.npz',counts=counts,raw_page_offsets=offsets,code_record_starts0=starts[0],code_record_starts1=starts[1])
with (D/'index.npz').open('rb') as f:os.fsync(f.fileno())
handles=[p.open('rb') for p in raw];paths=[D/f'codes7_file{d}.bin' for d in (0,1)];outs=[p.open('xb') for p in paths];hashes=[hashlib.sha256(),hashlib.sha256()];dt=np.dtype([('id','<u4'),('v','u1',128)])
x=np.empty((CHUNK,128),'f4');used=0;segments=[];vectors=0;rawread=0;written=0;chunknumber=0;start=time.monotonic();encode_seconds=0.
with (D/'chunks.jsonl').open('x') as journal:
 def flush():
  global used,segments,vectors,written,chunknumber,encode_seconds
  if not used:return
  t=time.monotonic();code=pq.compute_codes(x[:used]);encode_seconds+=time.monotonic()-t
  assert code.dtype==np.uint8 and code.shape==(used,7) and code.nbytes==used*7;at=0
  for cell,local,n in segments:
   shard=cell%2;assert outs[shard].tell()==(int(starts[shard][cell//2])+local)*7
   payload=code[at:at+n].tobytes();assert outs[shard].write(payload)==len(payload);hashes[shard].update(payload);written+=len(payload);at+=n
  assert at==used
  for f in outs:f.flush();os.fsync(f.fileno())
  vectors+=used;chunknumber+=1
  journal.write(json.dumps(dict(chunk=chunknumber,vectors=used,first_cell=segments[0][0],first_local=segments[0][1],last_cell=segments[-1][0],last_local_end=segments[-1][1]+segments[-1][2],encoded_interleaved_sha256=ah(code),output_bytes=[f.tell() for f in outs]))+'\n');journal.flush();os.fsync(journal.fileno())
  atomic(D/'checkpoint.json',dict(chunks=chunknumber,vectors=vectors,raw_record_read_bytes=rawread,code_output_bytes=written,last_cell=segments[-1][0],last_local_end=segments[-1][1]+segments[-1][2],wall_seconds=time.monotonic()-start))
  assert written<=F['output_bytes'] and shutil.disk_usage(D).free>=F['disk_reserve_bytes'];assert {str(p):strongstat(p) for p in raw}==rawstats
  used=0;segments=[]
  if chunknumber%32==0:print('VECTORS',vectors,flush=True)
 for cell,n0 in enumerate(counts):
  n=int(n0);local=0
  while local<n:
   assert time.monotonic()-start<21600;take=min(n-local,CHUNK-used);shard=cell%2;handles[shard].seek(int(offsets[cell])*4096+local*132);records=np.fromfile(handles[shard],dt,take);assert len(records)==take and np.all(records['id']<1000000000);rawread+=take*132
   x[used:used+take]=records['v'];x[used:used+take,:64]-=centers[0,cell//1024];x[used:used+take,64:]-=centers[1,cell%1024];segments.append((cell,local,take));used+=take;local+=take
   if used==CHUNK:flush()
 flush()
for f in outs+handles:f.close()
assert vectors==1000000000 and rawread==132000000000 and written==7000000000
for d,p in enumerate(paths):assert p.stat().st_size==int(starts[d][-1])*7
actual={p.name:sha(p) for p in paths};assert all(actual[p.name]==h.hexdigest() for p,h in zip(paths,hashes))
assert {str(p):strongstat(p) for p in raw}==rawstats and sha(fp)==fh
for n,h in F['sources'].items():assert sha(R/n)==h
for p,h in F['inputs'].items():assert sha(p)==h
assert sum(p.stat().st_size for p in D.iterdir() if p.is_file())<=F['output_bytes']
atomic(D/'complete.json',dict(complete=True,freeze_sha256=fh,contract_sha256=sha(D/'contract.json'),index_sha256=sha(D/'index.npz'),journal_sha256=sha(D/'chunks.jsonl'),vectors=vectors,raw_record_read_bytes=rawread,output_code_bytes=written,output_sha256=actual,codebook_content_sha256=ah(book),hash_verification_read_bytes=hashbytes,encode_seconds=encode_seconds,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Offline full1B7B build in audited geometry order. Independent sampled recoding and native quality/cost still required. No query or GPU evidence.'))
print('COMPLETE',flush=True)
