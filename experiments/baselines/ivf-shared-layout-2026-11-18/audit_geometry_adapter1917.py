"""Remote complete-only Stage B artifact audit; two pre-frozen score replays."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import ast,hashlib,json,resource,signal,socket,time
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3));resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.alarm(1800)
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate');D=O/'geometry_native1917_v1/adapter';C=D.parent/'construction';start=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def readrow(path,i,dtype,width):
 with Path(path).open('rb') as f:f.seek(8+i*np.dtype(dtype).itemsize*width);x=np.fromfile(f,dtype=dtype,count=width)
 assert len(x)==width;return x
samplepath=O/'geometry_native1917_adapter_audit_sample_v1.json';assert sha(samplepath)=='d24d3ec840d47c83371dddb4df95503a8e54a5a5074fa4326ceb5120cf37ed77';sample=load(samplepath)
t=load(O/'geometry_native1917_adapter_watchdog_v1/terminal.json');assert t['complete'] and t['returncode']==0 and t['reason'] is None
complete=load(D/'complete.json');assert complete['complete'] and (complete['queries'],complete['train_queries'],complete['eval_queries'])==(1981,1917,64)
completehash=sha(D/'complete.json');launch=load(D/'launch_manifest.json');sourcehash=sha(__file__)
freeze=O/'geometry_native1917_adapter_root_freeze_v1.json';freezehash=sha(freeze);assert freezehash=='7a4f52c7df634336857bb5e5110aa0df8ef5978bd94312e72fafdff03770196c'==launch['freeze_sha256'];F=load(freeze);assert F['authorized_adapter'] is True
assert F['source_sha256']==launch['source_sha256']
for p,h in F['input_sha256'].items():assert sha(p)==h
for p,h in launch['source_sha256'].items():assert sha(R/p)==h
assert launch['source_sha256']['adapt_geometry_native1917.py']=='556a524aeaa2f79f2327aea023c07d252a284967eb1afab859ad30d11055d14d'
A=load(C/'independent_audit_v1/summary.json');assert A['complete'] and A['construction_complete_sha256']==sha(C/'complete.json')==launch['construction_complete_sha256']
construction=load(C/'complete.json');assert A['inverse_file_sha256']==construction['inverse_file_sha256'];assert sha(C/'index.npz')==construction['index_sha256']
m=load(O/'training1917_membership_v1/manifest.json');assert sha(O/'training1917_membership_v1/manifest.json')==sample['membership_sha256'];qids=m['train_query_ids']+m['uniform64'];assert len(set(qids))==1981
rng=np.random.default_rng(20261129);assert sample['sample']==dict(train=int(rng.choice(m['train_query_ids'])),eval=int(rng.choice(m['uniform64'])))
for n,h in complete['outputs'].items():assert sha(D/n)==h
rows=[json.loads(s) for s in (D/'queries.jsonl').read_text().splitlines()];assert [r['qid'] for r in rows]==qids and [r['role'] for r in rows]==['train']*1917+['eval']*64
assert launch['query_ids']==qids and launch['roles']==['train']*1917+['eval']*64
csr=np.fromfile(D/'query_offsets.u64',dtype='<u8');qq=np.fromfile(D/'query_ids.u32',dtype='<u4');assert np.array_equal(qq,qids) and len(csr)==1982 and csr[0]==0 and np.all(csr[1:]>csr[:-1]) and int(csr[-1])==complete['csr_page_incidents']
for n in ['coorder_pages.u64','coorder_masks.u64']:assert (D/n).stat().st_size==int(csr[-1])*8
pagesfile=np.memmap(D/'coorder_pages.u64',dtype='<u8',mode='r');masksfile=np.memmap(D/'coorder_masks.u64',dtype='<u8',mode='r')
idx=np.load(C/'index.npz');icells=idx['cells'];packed=idx['packed_offsets'];inverse=np.memmap(C/'inverse.u32',dtype='<i4',mode='r');inverse_stat=stat(C/'inverse.u32')
assert inverse.nbytes==construction['packed_inverse_bytes']
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
codepaths={6:[O/'full_pq8x6_file0.bin',O/'full_pq8x6_file1.bin']};books={6:np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)};assert ah(books[6])=='bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83'
rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];observed=[*rawpaths,*codepaths[6],B/'query.bin',B/'gt.bin',B/'base.bin'];observed_stats={str(p):stat(p) for p in observed}
for p,s in observed_stats.items():assert s==launch['provenance'][p]
ns=dict(np=np,counts=counts,centers=centers,starts=starts,codepaths=codepaths,books=books)
fns=[n for n in ast.parse((R/'geometry_qualified16.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('native_emulation','select')];assert len(fns)==2;exec(compile(ast.Module(body=fns,type_ignores=[]),'frozen_native_emulation','exec'),ns)
train={r['qid']:r for r in map(json.loads,(O/'native_training1917_v1/rows.jsonl').read_text().splitlines())};parity=load(O/'native_training1917_v1/parity.json');ev={r['qid']:r for r in parity['rows'] if r['qid'] in set(m['uniform64'])}
nc=load(O/'native_training1917_v1/complete.json');assert nc['complete'] and parity['complete'] and sha(O/'native_training1917_v1/rows.jsonl')==nc['rows_sha256'] and sha(O/'native_training1917_v1/parity.json')==nc['parity_sha256']
oldfreeze=load(O/'native_training1917_root_freeze_v1.json');assert sha(O/'native_training1917_root_freeze_v1.json')=='040e5ece423434ea912a8f69cd0c127af1eb3c62b10c7cfed6d5139f3ae1a78b'
priorpath=R/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json';priorhash=sha(priorpath);prior=load(priorpath)['ordinary_serving_sample64_6_custom_v1']['rows'];assert len(prior)==192
out=D/'independent_audit_v1';assert not out.exists();out.mkdir()
def relocate(pos,cells,ends):
 j=np.searchsorted(ends,pos,side='right')-1;c=cells[j];ix=np.searchsorted(icells,c);assert np.array_equal(icells[ix],c)
 return (ends[j]+inverse[packed[ix]+pos-ends[j]]).astype('<i4')
def address(pos,cells,ends,new=None):
 j=np.searchsorted(ends,pos,side='right')-1;c=cells[j].astype('i8');p=pos if new is None else new
 return c%2*(1<<50)+offsets[c].astype('i8')*4096+(p-ends[j])*132
# Independent fixed-three-sector expansion, rather than adapter's byte/page loop.
def descriptor(addr):
 assert np.all(addr%4==0)
 sectors=(addr[:,None]//64+np.arange(3)).reshape(-1).astype('u8');pk=sectors//64
 uniq,first,inv=np.unique(pk,return_index=True,return_inverse=True);mask=np.zeros(len(uniq),'u8');np.bitwise_or.at(mask,inv,np.left_shift(np.uint64(1),sectors%64));order=np.argsort(first)
 return uniq[order],mask[order],int(np.count_nonzero(addr%4096+132>4096))
replay=[];checked=0
for j,row in enumerate(rows):
 qi=row['qid'];role=row['role'];path=D/'queries'/f'q{qi}.npz';assert sha(path)==row['output_npz_sha256'];z=np.load(path);cells=z['cells'];ends=z['ends'];oldpos=z['coorder_original_positions'];newpos=z['coorder_new_positions'];assert int(z['query_id'])==qi and oldpos.shape==newpos.shape==(50000,)
 assert len(np.unique(cells))==317 and len(ends)==318 and ends[0]==0 and np.array_equal(np.diff(ends),counts[cells]);assert np.all(newpos[1:]>newpos[:-1]) and np.all((oldpos>=0)&(oldpos<ends[-1])) and len(np.unique(oldpos))==50000
 refpath=O/'native_training1917_v1/training'/f'q{qi}.npz' if role=='train' else O/f'ordinary_serving_sample64_6_custom_v1/q{qi}_pass0.npz';ref=train[qi] if role=='train' else ev[qi];rh=sha(refpath);assert rh==row['source_trace_sha256']==(ref['npz_sha256'] if role=='train' else oldfreeze['reference_file_sha256'][str(refpath)])
 rz=np.load(refpath);original=rz['positions'];assert np.array_equal(rz['cells'],cells) and np.array_equal(rz['ends'],ends);assert row['actual_full_gpu_score_sha256']==ref['actual_full_gpu_score_sha256'] and row['old_topR_exact']
 assert np.array_equal(relocate(oldpos,cells,ends),newpos) and ah(newpos)==row['coorder_new_positions_sha256'] and ah(oldpos)==row['coorder_original_positions_sha256']
 assert len(np.setxor1d(original,oldpos))==row['new_tie_only_changes']*2
 pp,mm,cross=descriptor(address(oldpos,cells,ends,newpos));lo,hi=map(int,csr[j:j+2]);assert np.array_equal(pp,pagesfile[lo:hi]) and np.array_equal(mm,masksfile[lo:hi]);assert ah(pp)==row['ordered_page_sha256'] and ah(mm)==row['ordered_mask_sha256'] and len(pp)==row['coorder_pages'] and cross==row['crossing_records']
 assert row['rawquality_executed']==(role=='eval')
 if role=='eval':
  refs=[r for r in prior if r['qid']==qi];assert len(refs)==3 and {r['repeat'] for r in refs}=={0,1,2}
  for r in refs:
   x=row['fixed_original'];v=row['original_quality'];assert x['pages']==r['raw_pages']==x['full_output_model']['senses'];assert abs(x['full_output_model']['service_us']-r['hbf_service_us'])<1e-8;assert v['strict_id_recall']==r['strict_recall'] and v['distance_threshold_recall']==r['distance_recall']
  for name,aa in [('fixed_original',address(original,cells,ends)),('fixed_relocated',address(original,cells,ends,relocate(original,cells,ends))),('actual_coorder',address(oldpos,cells,ends,newpos))]:
   p0,m0,c0=descriptor(aa);v=row[name];assert len(p0)==v['pages']==v['full_output_model']['senses'] and ah(p0)==v['ordered_page_sha256'] and ah(m0)==v['ordered_mask_sha256'];assert v['crossing_records']==c0 and v['full_output_bytes']==len(p0)*4096 and v['sector_output_bytes']==sum(int(x).bit_count()*64 for x in m0)
 if qi in sample['sample'].values():
  qb=readrow(B/'query.bin',qi,'u1',128);scores=ns['native_emulation'](6,qb.astype('f4'),cells,ends);assert ah(scores)==row['actual_full_gpu_score_sha256'];n=int(ends[-1]);allold=np.arange(n,dtype='i4');newrank=relocate(allold,cells,ends);sel,th,_=ns['select'](scores,newrank,50000);sel=sel[np.argsort(newrank[sel],kind='stable')];assert np.array_equal(sel,oldpos);orig,th0,_=ns['select'](scores,allold,50000);assert np.array_equal(orig,original) and th0==th
  rec=dict(qid=qi,role=role,full_adc_sha256=ah(scores),selection_exact=True)
  if role=='eval':
   union=np.union1d(original,oldpos);jj=np.searchsorted(ends,union,side='right')-1;ids=np.empty(len(union),'u4');dist=np.empty(len(union),'i8');rawbytes=0
   for cj in np.unique(jj):
    cell=int(cells[cj]);take=jj==cj
    with rawpaths[cell%2].open('rb') as f:f.seek(int(offsets[cell])*4096);raw=np.fromfile(f,dtype=np.dtype([('id','<u4'),('v','u1',128)]),count=int(counts[cell]))
    assert len(raw)==counts[cell];rawbytes+=raw.nbytes;v=raw[union[take]-ends[cj]];ids[take]=v['id'];diff=v['v'].astype('i4')-qb.astype('i4');dist[take]=(diff*diff).sum(1,dtype='i8')
   truth=readrow(B/'gt.bin',qi,'<u4',100);gv=readrow(B/'base.bin',int(truth[9]),'u1',128);tau=int(((gv.astype('i4')-qb.astype('i4'))**2).sum(dtype='i8'))
   for name,pos in [('original_quality',original),('coorder_quality',oldpos)]:
    loc=np.searchsorted(union,pos);top=loc[np.lexsort((ids[loc],dist[loc]))[:10]];v=row[name];assert ah(ids[top])==v['top10_ids_sha256'] and ah(dist[top])==v['top10_distances_sha256'];assert float(np.isin(ids[top],truth[:10]).mean())==v['strict_id_recall'] and float(np.count_nonzero(dist[top]<=tau)/10)==v['distance_threshold_recall']
   rec.update(raw_quality_exact=True,raw_read_bytes=rawbytes)
  replay.append(rec);del scores,allold,newrank
 checked+=1
 if checked%128==0:print('CHECKED',checked,flush=True)
assert checked==1981 and len(replay)==2
assert sha(D/'complete.json')==completehash and sha(__file__)==sourcehash and sha(priorpath)==priorhash and stat(C/'inverse.u32')==inverse_stat
assert sha(freeze)==freezehash
for p,h in F['input_sha256'].items():assert sha(p)==h
for p,h in F['source_sha256'].items():assert sha(R/p)==h
for n,h in complete['outputs'].items():assert sha(D/n)==h
for p,s in observed_stats.items():assert stat(p)==s
summary=dict(complete=True,adapter_complete_sha256=completehash,source_sha256=sourcehash,sample_manifest_sha256=sha(samplepath),queries_checked=checked,all_candidate_inverse_order_checks=True,all_ordered_csr_masks_checks=True,all_stored_native_score_digest_matches=True,all64_prior_quality_service_parity=True,sample_replays=replay,elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='CPU-only completed artifact audit; full ADC recomputed only two pre-frozen queries, raw quality one eval query. All64 are development. No bank fit, physical rewrite, new confirmation, GPU or E2E.')
with (out/'summary.json').open('x') as f:json.dump(summary,f,indent=2);f.flush();os.fsync(f.fileno())
print('COMPLETE',flush=True)
