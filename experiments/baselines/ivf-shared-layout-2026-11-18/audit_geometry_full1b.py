"""SOURCE ONLY. Independent completed full1B co-rewrite audit, no query/GPU.
Audit freeze: authorized_audit, rewrite_freeze path+SHA, source_sha256 audit hash,
wall_seconds=7200,memory_bytes=16GiB,sample_payload_cap_bytes=2GiB.
Source/raw/code stats bind worker provenance; all output hashes streamed once.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,ast,hashlib,json,resource,signal,socket,time
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate');D=O/'geometry_full1b_v1';C=O/'geometry_native1917_v1/construction';W=O/'geometry_full1b_watchdog_v1';hashbytes=0

def sha(p):
 global hashbytes
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while v:=f.read(8*1024**2):h.update(v);hashbytes+=len(v)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);args=ap.parse_args();af=Path(args.freeze);AF=load(af)
assert AF['authorized_audit'] is True and AF['wall_seconds']==7200 and AF['memory_bytes']==16*1024**3 and AF['sample_payload_cap_bytes']==2*1024**3
resource.setrlimit(resource.RLIMIT_AS,(AF['memory_bytes'],AF['memory_bytes']));resource.setrlimit(resource.RLIMIT_CPU,(7200,7200));signal.alarm(7200);start=time.monotonic();selfhash=sha(__file__);assert selfhash==AF['source_sha256'];afhash=sha(af)
t=load(W/'terminal.json');assert t['complete'] is True and t['returncode']==0 and t['reason'] is None
process=load(W/'process.json');assert not Path(f"/proc/{process['pid']}").exists()
rf=Path(AF['rewrite_freeze']);assert sha(rf)==AF['rewrite_freeze_sha256']==t['freeze_sha256'];F=load(rf);assert F['authorized_rewrite'] is True
for n,h in F['source_sha256'].items():assert sha(R/n)==h
for p,h in F['input_sha256'].items():assert sha(p)==h
complete=load(D/'complete.json');contract=load(D/'contract.json');ch=sha(D/'complete.json')
assert complete['complete'] is True and complete['vectors']==1000000000 and complete['cells']==1048576 and complete['all_original_ids_exact_once'] is True
assert contract['freeze_sha256']==sha(rf) and contract['input_sha256']==F['input_sha256'] and contract['source_sha256']==F['source_sha256']
assert ch==t['bindings']['complete_sha256'] and sha(D/'contract.json')==complete['contract_sha256']==t['bindings']['contract_sha256']
assert complete['output_sha256']==t['bindings']['output_sha256'] and set(complete['output_sha256'])=={'raw_file0.bin','raw_file1.bin','codes6_file0.bin','codes6_file1.bin','inverse.u32'}
for name,key in [('index.npz','index_sha256'),('cells.jsonl','journal_sha256')]:assert sha(D/name)==complete[key]
originals=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin'),O/'full_pq8x6_file0.bin',O/'full_pq8x6_file1.bin',C/'inverse.u32']
assert {str(p):stat(p) for p in originals}==contract['raw_code_inverse_provenance'];originalstats={str(p):stat(p) for p in originals}
outputs=[D/n for n in complete['output_sha256']];outputstats={str(p):stat(p) for p in outputs}
# Full OUTPUT integrity once. Old134GB raw corpus is not scanned.
for p in outputs:assert sha(p)==complete['output_sha256'][p.name]
layout=np.load(B/'imi-layout.npz');counts=layout['counts'].astype('i8');offsets=layout['offsets'].astype('i8');assert len(counts)==1048576 and int(counts.sum())==1000000000
extent=(counts*132+4095)//4096;globalstarts=np.r_[0,np.cumsum(counts)];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
idx=np.load(D/'index.npz');assert np.array_equal(idx['counts'],counts) and np.array_equal(idx['raw_page_offsets'],offsets) and np.array_equal(idx['inverse_record_offsets'],globalstarts)
for d in (0,1):
 assert np.array_equal(idx[f'code_record_starts{d}'],starts[d]);assert np.array_equal(offsets[d::2],np.r_[0,np.cumsum(extent[d::2])[:-1]])
 assert (D/f'raw_file{d}.bin').stat().st_size==int(extent[d::2].sum())*4096==originals[d].stat().st_size
 assert (D/f'codes6_file{d}.bin').stat().st_size==int(starts[d][-1])*6==originals[2+d].stat().st_size
assert (D/'inverse.u32').stat().st_size==4000000000
A=load(C/'independent_audit_v1/summary.json');AC=load(C/'complete.json');assert A['complete'] and A['construction_complete_sha256']==sha(C/'complete.json')
assert all(A[k] for k in ('all_cell_bijections_and_offsets','all_cell_forward_inverse_hashes','all_cache_matches'))
assert sha(C/'inverse.u32')==A['inverse_file_sha256']==AC['inverse_file_sha256']
oldidx=np.load(C/'index.npz');cached=oldidx['cells'];oldstarts=oldidx['packed_offsets'];assert np.array_equal(oldidx['counts'],counts[cached]) and np.array_equal(oldstarts,np.r_[0,np.cumsum(counts[cached])])
cachemap=np.full(len(counts),-1,'i4');cachemap[cached]=np.arange(len(cached),dtype='i4');sample=F['independent_samples'];assert sample==contract['independent_samples'] and sample['seed']==20261129
rng=np.random.default_rng(20261129);missing=np.flatnonzero((cachemap<0)&(counts>0));existing=np.flatnonzero((cachemap>=0)&(counts>0))
assert sample['missing_cells']==list(map(int,rng.choice(missing,16,replace=False))) and sample['cached_cells']==list(map(int,rng.choice(existing,16,replace=False)))
sampleids=sample['missing_cells']+sample['cached_cells'];assert len(set(sampleids))==32;samplebytes=sum(int(counts[c])*138 for c in sampleids);assert samplebytes<=AF['sample_payload_cap_bytes'],'Frozen sample above cap: stop, no resampling'
geo=R/'geometry_1b_q1793.py';assert sha(geo)=='a8b9d6a7f3b681ed092959b9bf6f221553630467b225d3da60b9ad9e6515e94a';fn=next(n for n in ast.parse(geo.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='geometry');ns=dict(np=np,LEAF=31);exec(compile(ast.Module(body=[fn],type_ignores=[]),str(geo),'exec'),ns)
out=D/'independent_audit_v1';assert not out.exists();out.mkdir();atomic(out/'launch.json',dict(audit_freeze_sha256=afhash,rewrite_freeze_sha256=sha(rf),complete_sha256=ch,source_sha256=selfhash,sample=sample,sample_old_payload_bytes=samplebytes,scope='Full output integrity and metadata; all-cell inverse/cache/padding;32 frozen raw-code/geometry replays only'))
newinverse=np.memmap(D/'inverse.u32',dtype='<i4',mode='r');oldinverse=np.memmap(C/'inverse.u32',dtype='<i4',mode='r');rawnew=[(D/f'raw_file{d}.bin').open('rb') for d in (0,1)];codenew=[(D/f'codes6_file{d}.bin').open('rb') for d in (0,1)];oldhandles=[p.open('rb') for p in originals[:4]];dt=np.dtype([('id','<u4'),('v','u1',128)]);samples=[];paddingbytes=0;reused=0;new=0;allvectors=0
with (D/'cells.jsonl').open() as journal:
 for c,n0 in enumerate(counts):
  n=int(n0);d=c%2;row=json.loads(next(journal));ci=int(cachemap[c]);pad=int(extent[c])*4096-n*132
  assert row['cell']==c and row['count']==n and row['reused_inverse']==(ci>=0) and row['raw_offset']==int(offsets[c])*4096 and row['code_offset']==int(starts[d][c//2])*6 and row['inverse_offset']==int(globalstarts[c])*4 and row['padding']==pad
  inv=np.asarray(newinverse[int(globalstarts[c]):int(globalstarts[c+1])]);assert ah(inv)==row['inverse_sha256'] and np.array_equal(np.sort(inv),np.arange(n,dtype='i4'))
  perm=np.empty(n,'i4');perm[inv]=np.arange(n,dtype='i4');assert ah(perm)==row['forward_sha256'] and np.array_equal(inv[perm],np.arange(n,dtype='i4'))
  if ci>=0:assert np.array_equal(inv,oldinverse[int(oldstarts[ci]):int(oldstarts[ci+1])]);reused+=n
  else:new+=n
  if pad:
   rawnew[d].seek(int(offsets[c])*4096+n*132);padding=rawnew[d].read(pad);assert len(padding)==pad and not any(padding);paddingbytes+=pad
  if c in sampleids:
   oldhandles[d].seek(int(offsets[c])*4096);raw=np.fromfile(oldhandles[d],dt,n);oldhandles[2+d].seek(int(starts[d][c//2])*6);code=np.fromfile(oldhandles[2+d],'u1',n*6).reshape(n,6)
   rawnew[d].seek(int(offsets[c])*4096);actual=np.fromfile(rawnew[d],dt,n);codenew[d].seek(int(starts[d][c//2])*6);actualcode=np.fromfile(codenew[d],'u1',n*6).reshape(n,6)
   assert len(raw)==len(actual)==n and np.all(raw['id']<1000000000) and len(np.unique(raw['id']))==n
   assert np.array_equal(ns['geometry'](raw['v'],raw['id']),perm)
   assert np.array_equal(actual,raw[perm]) and np.array_equal(actualcode,code[perm]) and ah(actual)==row['raw_record_sha256'] and ah(actualcode)==row['code_sha256']
   samples.append(dict(cell=c,records=n,reused_inverse=ci>=0,geometry_exact=True,raw_code_copermutation_exact=True,original_ids_preserved=True));del raw,code,actual,actualcode
  allvectors+=n
  if (c+1)%65536==0:print('AUDITED_CELLS',c+1,flush=True)
 assert not journal.read().strip()
for f in rawnew+codenew+oldhandles:f.close()
assert len(samples)==32 and allvectors==1000000000 and reused==complete['reused_geometry_vectors']==813115327 and new==complete['new_geometry_vectors']==186884673
assert paddingbytes==sum(originals[d].stat().st_size for d in (0,1))-132000000000
assert complete['raw_record_read_bytes']==132000000000 and complete['code_read_bytes']==6000000000 and complete['inverse_read_bytes']==reused*4
assert complete['output_payload_bytes']==sum(p.stat().st_size for p in outputs)
cp=load(D/'checkpoint.json');assert cp['committed_cells']==1048576 and cp['vectors']==1000000000 and cp['output_payload_bytes']==complete['output_payload_bytes']
assert {str(p):stat(p) for p in originals}==originalstats and {str(p):stat(p) for p in outputs}==outputstats
assert sha(D/'complete.json')==ch and sha(D/'cells.jsonl')==complete['journal_sha256'] and sha(D/'index.npz')==complete['index_sha256'] and sha(__file__)==selfhash and sha(af)==afhash and sha(rf)==AF['rewrite_freeze_sha256']
for n,h in F['source_sha256'].items():assert sha(R/n)==h
for p,h in F['input_sha256'].items():assert sha(p)==h
atomic(out/'summary.json',dict(complete=True,rewrite_complete_sha256=ch,audit_freeze_sha256=afhash,source_sha256=selfhash,global_output_hashes_verified=True,all_cell_inverse_bijections_offsets=True,all_cached_inverse_matches=True,all_padding_zero=True,padding_bytes_checked=paddingbytes,cells=1048576,vectors=1000000000,sample_replays=samples,sample_old_payload_bytes=samplebytes,sample_new_payload_bytes=samplebytes,hash_read_bytes=hashbytes,elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='No query/GPU. Global output integrity, all inverse/cache/padding audited; raw/code co-permutation and geometry recomputed on32 frozen fullcells. Worker all-ID coverage assertion bound, not independently rescanned over1B rawIDs. Actual native parity/quality remains a separate gate.'))
print('COMPLETE',flush=True)
