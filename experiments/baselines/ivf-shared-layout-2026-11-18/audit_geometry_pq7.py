"""SOURCE ONLY independent completed7B fullcode hash+256cell recoding audit.
No query/GT/GPU; one1CPU/4GiB/1800s audit. --freeze is build freeze.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,resource,signal,socket,time
from pathlib import Path
import numpy as np
import faiss
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident7';D=O/'geometry_codes_v1';G=R/'resident6/geometry_full1b_v1';B=Path('/data/bigann1b-gate')
resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3));resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.alarm(1800);faiss.omp_set_num_threads(1);start=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while v:=f.read(8*1024**2):h.update(v)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);args=ap.parse_args();fp=Path(args.freeze);F=load(fp);fh=sha(fp)
assert F['authorized_build7'] and sha(__file__)==F['sources']['audit_geometry_pq7.py'] and faiss.__version__==F['faiss_version']
t=load(O/'geometry_codes_watchdog_v1/terminal.json');assert t['complete'] and t['returncode']==0 and t['reason'] is None and t['freeze_sha256']==fh
proc=load(O/'geometry_codes_watchdog_v1/process.json');assert not Path(f"/proc/{proc['pid']}").exists() and not Path(f"/proc/{proc['wrapper_pid']}").exists()
c=load(D/'complete.json');contract=load(D/'contract.json');ch=sha(D/'complete.json');assert c['complete'] and c['freeze_sha256']==fh and t['bindings']['complete_sha256']==ch
assert contract['freeze_sha256']==fh and contract['input_sha256']==F['inputs'] and contract['source_sha256']==F['sources']
for n,h in F['sources'].items():assert sha(R/n)==h
for p,h in F['inputs'].items():assert sha(p)==h
for n,k in [('contract.json','contract_sha256'),('index.npz','index_sha256'),('chunks.jsonl','journal_sha256')]:assert sha(D/n)==c[k]
assert c['vectors']==1000000000 and c['output_code_bytes']==7000000000 and c['raw_record_read_bytes']==132000000000
assert set(c['output_sha256'])=={'codes7_file0.bin','codes7_file1.bin'} and t['bindings']['output_sha256']==c['output_sha256']
codepaths=[D/f'codes7_file{d}.bin' for d in (0,1)];codeprov={str(p):stat(p) for p in codepaths}
for p in codepaths:assert sha(p)==c['output_sha256'][p.name]
idx=np.load(D/'index.npz');physical=np.load(G/'index.npz');counts=idx['counts'];offsets=idx['raw_page_offsets'];starts=[idx['code_record_starts0'],idx['code_record_starts1']]
for n in idx.files:assert np.array_equal(idx[n],physical[n])
assert counts.shape==(1048576,) and int(counts.sum())==1000000000
for d in (0,1):assert np.array_equal(starts[d],np.r_[0,np.cumsum(counts[d::2])]) and codepaths[d].stat().st_size==int(starts[d][-1])*7
rawpaths=[G/f'raw_file{d}.bin' for d in (0,1)];rawprov={str(p):stat(p) for p in rawpaths};assert rawprov==contract['raw_provenance']
AW=R/'resident6/geometry_full1b_audit_wrapper_v1';cert=load(AW/'certificate.json');at=load(AW/'terminal.json');before=load(AW/'before.json');pa=load(G/'independent_audit_v1/summary.json');pc=load(G/'complete.json')
assert cert['complete'] is True and cert['returncode']==0 and cert['before_after_equal'] is True and sha(AW/'certificate.json')==contract['physical_certificate_sha256']
assert at['complete'] is True and at['returncode']==0 and at['reason'] is None and sha(AW/'terminal.json')==cert['wrapper_terminal_sha256']
assert sha(AW/'before.json')==cert['before_snapshot_sha256'] and before['strongstats']==cert['output_stats']
assert cert['rewrite_complete_sha256']==before['complete_sha256']==sha(G/'complete.json')==contract['physical_complete_sha256']
assert cert['audit_summary_sha256']==sha(G/'independent_audit_v1/summary.json')==contract['physical_audit_sha256'] and cert['auditor_source_sha256']==pa['source_sha256']
assert cert['output_sha256']==pc['output_sha256']==before['output_sha256']
assert cert['wrapper_freeze_sha256']==at['wrapper_freeze_sha256']==before['wrapper_freeze_sha256'] and cert['audit_freeze_sha256']==pa['audit_freeze_sha256']==before['audit_freeze_sha256']
assert {str(p):cert['output_stats'][str(p)] for p in rawpaths}==rawprov
pq=faiss.read_ProductQuantizer(str(O/'codec_pilot_v1/pq8x7.faiss'));book=faiss.vector_to_array(pq.centroids).reshape(8,128,16).copy();canonical=np.load(O/'codec_pilot_v1/centroids_canonical.npy');assert pq.code_size==7 and np.array_equal(book,canonical)
assert ah(book)==c['codebook_content_sha256']==contract['codebook_content_sha256']=='a19d738445db188189a7195ee7b23f6fa3484ff2565977802ebe145a1f8c48c7'
centers=np.load(B/'imi-centers.npz')['centers'];sample=F['independent_samples'];assert sample==contract['independent_samples'] and sample['seed']==20261130
assert sample['cells']==list(map(int,np.random.default_rng(20261130).choice(np.flatnonzero(counts>0),256,replace=False)))
assert sum(int(counts[cell])*132 for cell in sample['cells'])<=4*1024**3
# Journal coverage follows logical cell order, independent of shard write order.
prefix=np.r_[0,np.cumsum(counts)];done=0;lastbytes=np.zeros(2,'i8');chunks=0
with (D/'chunks.jsonl').open() as f:
 for row in map(json.loads,f):
  chunks+=1;assert row['chunk']==chunks and row['vectors']>0 and row['vectors']<=262144
  assert int(prefix[row['first_cell']])+row['first_local']==done
  done+=row['vectors'];assert int(prefix[row['last_cell']])+row['last_local_end']==done
  current=np.array(row['output_bytes'],'i8');assert np.all(current>=lastbytes) and int((current-lastbytes).sum())==row['vectors']*7;lastbytes=current
assert done==1000000000 and lastbytes.tolist()==[p.stat().st_size for p in codepaths]
checkpoint=load(D/'checkpoint.json');assert checkpoint['vectors']==done and checkpoint['chunks']==chunks and checkpoint['code_output_bytes']==7000000000
OUT=D/'independent_audit_v1';assert not OUT.exists();OUT.mkdir();rawhandles=[p.open('rb') for p in rawpaths];codehandles=[p.open('rb') for p in codepaths];dt=np.dtype([('id','<u4'),('v','u1',128)]);rows=[];rawread=0;coderead=0
for cell in sample['cells']:
 shard=cell%2;n=int(counts[cell]);recodedhash=hashlib.sha256();storedhash=hashlib.sha256()
 for lo in range(0,n,65536):
  size=min(65536,n-lo);rawhandles[shard].seek(int(offsets[cell])*4096+lo*132);rec=np.fromfile(rawhandles[shard],dt,size);assert len(rec)==size and np.all(rec['id']<1000000000);rawread+=size*132
  x=np.ascontiguousarray(rec['v'],dtype='f4');x[:,:64]-=centers[0,cell//1024];x[:,64:]-=centers[1,cell%1024]
  expected=pq.compute_codes(x);codehandles[shard].seek((int(starts[shard][cell//2])+lo)*7);actual=np.fromfile(codehandles[shard],'u1',size*7).reshape(size,7);coderead+=size*7;assert np.array_equal(actual,expected)
  # Independent7-bit labels→centroids versus Faiss decoder, all bits including crossing bytes.
  labels=(np.unpackbits(actual,axis=1,bitorder='little').reshape(size,8,7).astype('u2')*(1<<np.arange(7))).sum(2)
  decoded=np.concatenate([book[s,labels[:,s]] for s in range(8)],axis=1);assert np.array_equal(pq.decode(actual),decoded)
  recodedhash.update(expected.tobytes());storedhash.update(actual.tobytes())
 assert recodedhash.hexdigest()==storedhash.hexdigest();rows.append(dict(cell=cell,vectors=n,exact_recode=True,bitdecode_exact=True,code_sha256=storedhash.hexdigest()))
for f in rawhandles+codehandles:f.close()
assert len(rows)==256 and {str(p):stat(p) for p in rawpaths}==rawprov and {str(p):stat(p) for p in codepaths}==codeprov
assert sha(fp)==fh and sha(D/'complete.json')==ch
for n,h in F['sources'].items():assert sha(R/n)==h
for p,h in F['inputs'].items():assert sha(p)==h
result=dict(complete=True,build_complete_sha256=ch,freeze_sha256=fh,source_sha256=sha(__file__),global_code_hashes_verified=True,index_and_journal_coverage=True,sampled_cells=256,sampled_vectors=sum(r['vectors'] for r in rows),sample_rows=rows,exact_parity=True,immutable_sources_pass=True,raw_read_bytes=rawread,code_read_bytes=coderead,codebook_content_sha256=ah(book),wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Full7GB code integrity plus256 frozen completecell recoding in existing geometry order; no query/GPU/residency/quality claim.')
tmp=OUT/'summary.tmp'
with tmp.open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
tmp.replace(OUT/'summary.json');print('COMPLETE',flush=True)
