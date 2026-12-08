"""Stage B virtual coorder adapter; separate root gate. No bank fit or GPU."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import ast,argparse,hashlib,json,resource,socket,time
from pathlib import Path
from collections import OrderedDict
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
hash_read_bytes=0
def sha(p):
 global hash_read_bytes
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b);hash_read_bytes+=len(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
arg=argparse.ArgumentParser();arg.add_argument('--freeze',required=True);a=arg.parse_args();freeze=Path(a.freeze);F=load(freeze)
assert F['authorized_adapter'] is True and F['source_sha256'][Path(__file__).name]==sha(Path(__file__))
assert F['wall_seconds']==21600 and F['train_raw_quality'] is False and F['eval_queries']==64
freeze_hash=sha(freeze)
required_sources={'adapt_geometry_native1917.py','run_geometry_adapter.py','geometry_qualified16.py','legacy_simulate.py'}
assert required_sources<=set(F['source_sha256'])
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
for name,h in F['source_sha256'].items():assert sha(R/name)==h
for path,h in F['input_sha256'].items():assert sha(path)==h
C=O/'geometry_native1917_v1/construction';complete=load(C/'complete.json');contract=load(C/'contract.json');pre=load(O/'geometry_native1917_preflight.json')
construction_audit=load(C/'independent_audit_v1/summary.json')
assert construction_audit['complete'] and construction_audit['construction_complete_sha256']==sha(C/'complete.json')
assert construction_audit['all_cell_bijections_and_offsets'] and construction_audit['all_cell_forward_inverse_hashes'] and construction_audit['all_cache_matches']
assert complete['complete'] and sha(C/'contract.json')==complete['contract_sha256'] and sha(C/'index.npz')==complete['index_sha256']
assert sha(C/'inverse.u32')==complete['inverse_file_sha256'] and sha(C/'cells.jsonl')==complete['journal_sha256']
index=np.load(C/'index.npz');cell_index={int(c):i for i,c in enumerate(index['cells'])};packed=index['packed_offsets'];index_counts=index['counts']
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
codepaths={6:[O/'full_pq8x6_file0.bin',O/'full_pq8x6_file1.bin']};books={6:np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)}
assert ah(books[6])=='bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83'
audit=load(O/'full6_complete_audit.json')
for p in codepaths[6]:assert sha(p)==audit['file_sha256'][p.name]
rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];dt=np.dtype([('id','<u4'),('v','u1',128)])
def stats(paths):return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths}
assert stats(rawpaths)==contract['raw_provenance']
observed=[*rawpaths,*codepaths[6],B/'query.bin',B/'gt.bin',B/'base.bin',C/'inverse.u32'];provenance=stats(observed)
native=O/'native_training1917_v1';ni=load(native/'complete.json');ind=load(native/'independent_artifact_audit.json');m=load(O/'training1917_membership_v1/manifest.json')
assert ni['complete'] and ind['complete'] and all(ind['checks'].values()) and ind['complete_sha256']==sha(native/'complete.json')
assert sha(native/'rows.jsonl')==ni['rows_sha256'] and sha(native/'parity.json')==ni['parity_sha256']
train_rows={r['qid']:r for r in map(json.loads,(native/'rows.jsonl').read_text().splitlines())};parity=load(native/'parity.json');assert parity['complete']
eval_rows={r['qid']:r for r in parity['rows'] if r['qid'] in set(m['uniform64'])};assert len(train_rows)==1917 and len(eval_rows)==64
oldfreeze=load(O/'native_training1917_root_freeze_v1.json');qorder=m['train_query_ids']+m['uniform64'];assert len(set(qorder))==1981 and list(train_rows)==m['train_query_ids']
assert sha(O/'native_training1917_root_freeze_v1.json')=='040e5ece423434ea912a8f69cd0c127af1eb3c62b10c7cfed6d5139f3ae1a78b'
required_inputs=[C/'complete.json',C/'contract.json',C/'index.npz',C/'independent_audit_v1/summary.json',O/'geometry_native1917_preflight.json',O/'training1917_membership_v1/manifest.json',native/'complete.json',native/'independent_artifact_audit.json',native/'parity.json',native/'rows.jsonl',O/'native_training1917_root_freeze_v1.json',O/'native_confirmation/results.json',O/'full6_complete_audit.json',O/'pq8x6_centroids_canonical.npy',B/'imi-layout.npz',B/'imi-centers.npz']
assert set(map(str,required_inputs))<=set(F['input_sha256'])
consumed=load(O/'native_confirmation/results.json');assert consumed['complete']
for key,path in [('queries',B/'query.bin'),('ground_truth',B/'gt.bin'),('base_vectors',B/'base.bin')]:
 prior=consumed['config']['file_provenance'][key];assert str(path)==prior['path'] and provenance[str(path)]=={k:prior[k] for k in ['bytes','mtime_ns']}
assert provenance[str(B/'query.bin')]=={k:m['query_provenance'][k] for k in ['bytes','mtime_ns']}
source=R/'geometry_qualified16.py';assert sha(source)=='6a2317426731127810a618483ceed2adc0f20d74c71fcb72887e0eb856232190'
funcs=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ['native_emulation','select']];assert len(funcs)==2
namespace=dict(np=np,counts=counts,centers=centers,starts=starts,codepaths=codepaths,books=books)
exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),'exec'),namespace);emulate=namespace['native_emulation'];select=namespace['select']
assert sha(R/'legacy_simulate.py')=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
from legacy_simulate import simulate
D=O/'geometry_native1917_v1/adapter';assert not D.exists();D.mkdir();(D/'queries').mkdir()
atomic(D/'launch_manifest.json',dict(freeze_sha256=sha(freeze),source_sha256=F['source_sha256'],construction_complete_sha256=sha(C/'complete.json'),query_ids=qorder,roles=['train']*1917+['eval']*64,provenance=provenance,scope='Virtual fixed-ID relocation and virtual selection under coordered code positions; training no rawquality, fixed64 only quality/service; no bank fitting or GPU metadata assumption'))
def proc_io():return {k:int(v) for k,v in (line.split(':') for line in Path('/proc/self/io').read_text().splitlines())}
io_start=proc_io();start=time.monotonic();code_read=raw_read=boundary_base_read=gt_read=query_read=inverse_read=0;cache=OrderedDict();cache_bytes=0;LRU=512*1024**2;invfile=(C/'inverse.u32').open('rb')
def inverse(c):
 global cache_bytes,inverse_read
 if c in cache:a=cache.pop(c);cache[c]=a;return a
 j=cell_index[c];n=int(counts[c]);assert n==int(index_counts[j]);invfile.seek(int(packed[j])*4);a=np.fromfile(invfile,dtype='<i4',count=n);assert len(a)==n;inverse_read+=n*4
 # The complete packed-file hash already bound each slice; no synthetic missing-cell fallback.
 if a.nbytes<=LRU:
  while cache and cache_bytes+a.nbytes>LRU:_,old=cache.popitem(last=False);cache_bytes-=old.nbytes
  cache[c]=a;cache_bytes+=a.nbytes
 assert cache_bytes<=LRU
 return a
def addresses(pos,cells,ends,newrank=None):
 j=np.searchsorted(ends,pos,side='right')-1;c=cells[j];rank=pos if newrank is None else newrank[pos]
 return (c%2).astype('<i8')*(1<<50)+offsets[c].astype('<i8')*4096+(rank-ends[j]).astype('<i8')*132
def page_masks(address):
 result={};cross=0
 for value in map(int,address):
  left=132;cross+=int(value%4096+132>4096)
  while left:
   pg,off=divmod(value,4096);take=min(left,4096-off);bits=((1<<((off+take+63)//64))-1)^((1<<(off//64))-1);result[pg]=result.get(pg,0)|bits;left-=take;value+=take
 return np.asarray(list(result),dtype='<u8'),np.asarray(list(result.values()),dtype='<u8'),cross
def describe(address):
 pages,masks,cross=page_masks(address);request={int(p):int(v).bit_count()*64 for p,v in zip(pages,masks)}
 return dict(pages=len(pages),crossing_records=cross,record_bytes=len(address)*132,full_output_bytes=len(pages)*4096,sector_output_bytes=sum(request.values()),ordered_page_sha256=ah(pages),ordered_mask_sha256=ah(masks),full_output_model=simulate([request],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32))
def readrow(path,qi,dtype,width):
 with Path(path).open('rb') as f:f.seek(8+qi*np.dtype(dtype).itemsize*width);a=np.fromfile(f,dtype=dtype,count=width)
 assert len(a)==width;return a
csr_offsets=[0];journal=[];records_seen=0
with (D/'coorder_pages.u64').open('wb') as pageout,(D/'coorder_masks.u64').open('wb') as maskout,(D/'queries.jsonl').open('x') as querylog:
 for qi in qorder:
  assert time.monotonic()-start<21600 and stats(observed)==provenance
  assert sum(p.stat().st_size for p in D.rglob('*') if p.is_file())<=32*1024**3
  role='train' if qi in train_rows else 'eval';ref=train_rows[qi] if role=='train' else eval_rows[qi]
  path=native/'training'/f'q{qi}.npz' if role=='train' else O/f'ordinary_serving_sample64_6_custom_v1/q{qi}_pass0.npz'
  assert sha(path)==(ref['npz_sha256'] if role=='train' else oldfreeze['reference_file_sha256'][str(path)])
  z=np.load(path);cells=z['cells'];ends=z['ends'];original=z['positions'];n=int(ends[-1]);assert np.array_equal(np.diff(ends),counts[cells]) and original.shape==(50000,) and np.all(original[1:]>original[:-1])
  newrank=np.empty(n,dtype='<i4')
  for j,c0 in enumerate(cells):newrank[ends[j]:ends[j+1]]=ends[j]+inverse(int(c0))
  qbytes=readrow(B/'query.bin',qi,'u1',128);query_read+=128;scores=emulate(6,qbytes.astype('f4'),cells,ends);code_read+=n*6
  assert code_read<=pre['train_code_score_bytes']+pre['eval_code_score_bytes']
  scorehash=ah(scores);expected=ref['actual_full_gpu_score_sha256']
  if scorehash!=expected:
   atomic(D/'failed_score_gate.json',dict(qid=qi,role=role,expected=expected,actual=scorehash,scope='No tolerance fallback or inherited candidate quality'));raise RuntimeError('Native full score hash mismatch')
  old,threshold,_=select(scores,np.arange(n,dtype='i4'),50000);assert np.array_equal(old,original)
  chosen,newthreshold,_=select(scores,newrank,50000);assert threshold==newthreshold
  changed=np.setxor1d(old,chosen);assert np.all(scores[changed]==threshold)
  chosen=chosen[np.argsort(newrank[chosen],kind='stable')];newpositions=newrank[chosen];assert np.all(newpositions[1:]>newpositions[:-1])
  coaddresses=addresses(chosen,cells,ends,newrank);pages,masks,cross=page_masks(coaddresses)
  row=dict(qid=qi,role=role,source_trace_sha256=sha(path),actual_full_gpu_score_sha256=scorehash,old_topR_exact=True,new_tie_only_changes=len(changed)//2,coorder_new_positions_sha256=ah(newpositions),coorder_original_positions_sha256=ah(chosen),ordered_page_sha256=ah(pages),ordered_mask_sha256=ah(masks),coorder_pages=len(pages),crossing_records=cross,rawquality_executed=role=='eval')
  if role=='eval':
   union=np.union1d(old,chosen);jj=np.searchsorted(ends,union,side='right')-1;local=union-ends[jj];ids=np.empty(len(union),'u4');dist=np.empty(len(union),'i8')
   for j in np.unique(jj):
    c=int(cells[j]);take=jj==j
    with rawpaths[c%2].open('rb') as f:f.seek(int(offsets[c])*4096);rec=np.fromfile(f,dtype=dt,count=int(counts[c]))
    assert len(rec)==int(counts[c]);raw_read+=len(rec)*132;assert raw_read<=pre['eval_raw_quality_bytes_cap']
    selected=rec[local[take]];ids[take]=selected['id'];delta=selected['v'].astype('i4')-qbytes.astype('i4');dist[take]=(delta*delta).sum(1,dtype='i8');del rec,selected,delta
   assert (ids<1000000000).all();truth=readrow(B/'gt.bin',qi,'<u4',100);gt_read+=400;gtv=readrow(B/'base.bin',int(truth[9]),'u1',128);boundary_base_read+=128;tau=int(((gtv.astype('i4')-qbytes.astype('i4'))**2).sum(dtype='i8'))
   def quality(pos):
    where=np.searchsorted(union,pos);top=where[np.lexsort((ids[where],dist[where]))[:10]]
    return dict(strict_id_recall=float(np.isin(ids[top],truth[:10]).mean()),distance_threshold_recall=float(np.count_nonzero(dist[top]<=tau)/10),top10_ids_sha256=ah(ids[top]),top10_distances_sha256=ah(dist[top]))
   row.update(original_quality=quality(old),coorder_quality=quality(chosen),fixed_original=describe(addresses(old,cells,ends)),fixed_relocated=describe(addresses(old,cells,ends,newrank)),actual_coorder=describe(coaddresses))
   del union,jj,local,ids,dist
  out=D/'queries'/f'q{qi}.npz';tmp=out.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,query_id=qi,cells=cells,ends=ends,coorder_original_positions=chosen,coorder_new_positions=newpositions);f.flush();os.fsync(f.fileno())
  tmp.replace(out);qdir=os.open(out.parent,os.O_RDONLY)
  try:os.fsync(qdir)
  finally:os.close(qdir)
  row['output_npz_sha256']=sha(out)
  pageout.write(pages.tobytes());maskout.write(masks.tobytes());pageout.flush();maskout.flush();os.fsync(pageout.fileno());os.fsync(maskout.fileno());csr_offsets.append(csr_offsets[-1]+len(pages))
  querylog.write(json.dumps(row)+'\n');querylog.flush();os.fsync(querylog.fileno());journal.append(row)
  atomic(D/'checkpoint.json',dict(committed_queries=len(journal),committed_csr_end=csr_offsets[-1],code_score_bytes=code_read,eval_raw_quality_bytes=raw_read))
  records_seen+=50000;del scores,newrank,z,chosen,newpositions,original,pages,masks,coaddresses
  if len(journal)%64==0:print('QUERIES',len(journal),flush=True)
invfile.close();np.asarray(csr_offsets,dtype='<u8').tofile(D/'query_offsets.u64');np.asarray(qorder,dtype='<u4').tofile(D/'query_ids.u32')
for name in ['query_offsets.u64','query_ids.u32']:
 with (D/name).open('rb') as f:os.fsync(f.fileno())
assert len(journal)==1981 and code_read==pre['train_code_score_bytes']+pre['eval_code_score_bytes'] and stats(observed)==provenance
assert sha(freeze)==freeze_hash
for name,h in F['source_sha256'].items():assert sha(R/name)==h
for path,h in F['input_sha256'].items():assert sha(path)==h
outputs={p.name:sha(p) for p in [D/'coorder_pages.u64',D/'coorder_masks.u64',D/'query_offsets.u64',D/'query_ids.u32',D/'queries.jsonl']}
atomic(D/'complete.json',dict(complete=True,queries=1981,train_queries=1917,eval_queries=64,selected_records=records_seen,csr_page_incidents=csr_offsets[-1],outputs=outputs,code_score_bytes=code_read,eval_raw_quality_bytes=raw_read,gt_id_bytes=gt_read,boundary_base_vector_bytes=boundary_base_read,query_vector_bytes=query_read,inverse_slice_read_bytes=inverse_read,hash_verification_read_bytes=hash_read_bytes,process_io_start=io_start,process_io_end=proc_io(),process_io_scope='Adapter loop and terminal checks only; initial full-file hash reads excluded from OS delta, while hash_verification_read_bytes covers all sha() calls',logical_page_namespace='filebit at2^38; localpage in lower38bits; physical bank is localpage%256, not concatenated directory index%256',wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Virtual coorder candidate/data-layout diagnostic and forward query-page CSR; fixed64 quality/model only. No trained bank fit, online directory, physical rewrite, GPU timing or E2E claim.'))
print('COMPLETE',flush=True)
