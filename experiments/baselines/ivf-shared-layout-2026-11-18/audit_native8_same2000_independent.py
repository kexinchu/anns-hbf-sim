"""Complete-only independent audit, CPU only; no CuPy/CUDA imports."""
import os,socket
os.environ['OPENBLAS_NUM_THREADS']='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,hashlib,mmap,time,collections
import numpy as np
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');R=ROOT/'resident8';D=R/'native_validation_custom_v1';B=Path('/data/bigann1b-gate');t0=time.monotonic()
FREEZE_SHA='a59a9188a74ec5860b50c012f36750c0068cff7e5bc9bad3002c12ae23306944'
def filehash(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def arrhash(a,dtype):return hashlib.sha256(np.asarray(a,dtype=dtype).tobytes()).hexdigest()
summary=json.loads((D/'summary.json').read_text());assert summary['complete'] and summary['queries']==2000 and summary['actual_corpus_gpu_bytes']==8000000000
config=json.loads((D/'config.json').read_text());assert summary['config_sha256']==filehash(D/'config.json') and summary['rows_sha256']==filehash(D/'rows.jsonl');assert config['qids']==list(range(2000)) and config['widths']==[20000]
freeze_path=R/'native8_same2000_custom_root_freeze.json';assert filehash(freeze_path)==FREEZE_SHA==config['freeze_sha256'];freeze=json.loads(freeze_path.read_text());assert freeze['root_approved'];assert config['policy']==freeze['policy'] and summary['policy']==freeze['policy'] and config['environment']==freeze['environment']
for name,digest in freeze['source_hashes'].items():assert filehash(ROOT/name)==digest==config['source_hashes'][name]
assert config['raw_provenance']['helper_sha256']==freeze['source_hashes']['native_raw_validation.py']
complete=json.loads((R/'full_pq8x8_complete.json').read_text());audit=json.loads((R/'full8_complete_audit.json').read_text());assert complete['complete'] and audit['exact_parity'];assert summary['actual_file_sha256']==audit['file_sha256'];assert config['complete_sha256']==filehash(R/'full_pq8x8_complete.json') and config['audit_sha256']==filehash(R/'full8_complete_audit.json')
for name,info in config['file_provenance'].items():
 p=Path(name);assert p.stat().st_size==info['bytes'] and p.stat().st_mtime_ns==info['mtime_ns']
for name,info in config['raw_provenance']['query_gt_base_stats_headers'].items():
 p=Path(info['path']);assert p.stat().st_size==info['bytes'] and p.stat().st_mtime_ns==info['mtime_ns'];assert np.fromfile(p,'<u4',count=2).tolist()==info['header']
raw=[]
for info in config['raw_provenance']['raw_sources']:
 p=Path(info['path']);assert p.stat().st_size==info['bytes'] and p.stat().st_mtime_ns==info['mtime_ns'];v=np.memmap(p,'u1','r');assert hashlib.sha256(v[:1048576]).hexdigest()==info['first1MiB_sha256'];raw.append(v)
q=np.memmap(B/'query.bin','u1','r',offset=8,shape=(2000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(2000,100));base=np.memmap(B/'base.bin','u1','r',offset=8,shape=(1000000000,128));base._mmap.madvise(mmap.MADV_RANDOM)
reference=json.loads((R/'full8_validation_summary.json').read_text())['config'];assert hashlib.sha256(q.tobytes()).hexdigest()==reference['validation_query_bytes_sha256']==config['raw_provenance']['validation_query_bytes_sha256'];assert hashlib.sha256(gt.tobytes()).hexdigest()==reference['validation_gt_bytes_sha256']==config['raw_provenance']['validation_gt_bytes_sha256'];assert filehash(ROOT/'resident6/validation2000_routes.npz')==reference['frozen_routes_sha256']==config['frozen_routes_sha256'];assert filehash(B/'imi-layout.npz')==complete['layout_sha256']
route=np.load(ROOT/'resident6/validation2000_routes.npz');m=np.load(B/'imi-layout.npz');counts,offset=m['counts'],m['offsets'];rows=[json.loads(line) for line in (D/'rows.jsonl').read_text().splitlines()];assert len(rows)==2000 and [x['qid'] for x in rows]==list(range(2000));assert len(list(D.glob('q*.npz')))==2000
# Seed fixed before examining quality; include the two earlier interface diagnostics.
sample=set(map(int,np.random.default_rng(20261120).choice(2000,32,replace=False)))|{111,1793};dtype=np.dtype([('id','<u4'),('v','u1',128)]);checks=[];recall=[];distance=[];plans=collections.Counter();max_n=0
for row in rows:
 qi=row['qid'];z=np.load(D/f'q{qi:04d}.npz');assert int(z['query_id'])==qi;pos=z['positions'];cells=z['cells'];ends=z['ends'];assert np.array_equal(cells,route['probes'][qi]);assert np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])]);n=int(ends[-1]);max_n=max(max_n,n);assert n==row['routed_vectors'];assert len(pos)==min(20000,n)==row['actual_R'];assert row['requested_R']==20000 and row['retained_graph_repeat_equal'];assert pos.dtype==np.dtype('<i4') and pos.min()>=0 and pos.max()<n and np.all(np.diff(pos)>0)
 assert arrhash(pos,'<i4')==row['native_positions_i32_sha256'] and arrhash(pos,'<i8')==row['positions_i64_sha256'];j=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[j];c=cells[j];addresses=(c%2).astype('i8')*(1<<50)+offset[c].astype('i8')*4096+local*132;assert np.array_equal(addresses,z['raw_addresses']);pages=addresses//4096;cross=addresses%4096+132>4096;assert int(len(np.unique(np.r_[pages,pages[cross]+1])))==row['raw_pages']
 ids=np.asarray(row['top10_original_ids'],dtype='i8');ex=np.asarray(row['top10_squared_l2'],dtype='i8');assert ids.shape==ex.shape==(10,) and len(np.unique(ids))==10 and ids.min()>=0 and ids.max()<1000000000;assert np.array_equal(np.lexsort((ids,ex)),np.arange(10));actual=np.square(base[ids].astype('i4')-q[qi].astype('i4')).sum(1);assert np.array_equal(actual,ex);threshold=int(np.square(base[gt[qi,9]].astype('i4')-q[qi].astype('i4')).sum());assert threshold==row['gt_distance_threshold'];strict=float(np.isin(ids,gt[qi,:10]).mean());tied=float((ex<=threshold).mean());assert strict==row['strict_recall'] and tied==row['distance_recall'];recall.append(strict);distance.append(tied)
 plan=row['plan'];assert plan['n']==n and plan['k']==min(20000,n) and plan['bytes']<=plan['budget'];assert plan['kind'] in ('full','tiled');plans[plan['kind']]+=1
 full_need=4*n+8*((n+255)//256)+4*len(pos)+1036
 if full_need<=plan['budget']:assert plan['kind']=='full' and plan['bytes']==full_need
 else:
  legal=[];tile=1
  while tile<len(pos):tile*=2
  while tile<=n:
   need=4*tile+20*len(pos)+8*((tile+len(pos)+255)//256)+1040
   if need<=plan['budget']:legal.append((tile,need))
   tile*=2
  assert legal and plan['kind']=='tiled' and (plan['tile'],plan['bytes'])==legal[-1]
 if qi in sample:
  allids=np.empty(len(pos),'u4');allex=np.empty(len(pos),'i4')
  for jj in np.unique(j):
   mask=j==jj;cell=int(cells[jj]);off=int(offset[cell])*4096;records=raw[cell%2][off:off+int(counts[cell])*132].view(dtype)[local[mask]];allids[mask]=records['id'];allex[mask]=np.square(records['v'].astype('i4')-q[qi].astype('i4')).sum(1)
  assert len(np.unique(allids))==len(pos) and np.all(allids<1000000000);assert arrhash(allids,'<u4')==row['selected_original_ids_sha256'];top=np.lexsort((allids,allex))[:10];assert np.array_equal(allids[top],ids) and np.array_equal(allex[top],ex);checks.append(qi)
 for v in raw:v._mmap.madvise(mmap.MADV_DONTNEED)
 if qi%250==0:print('audited',qi,flush=True)
assert set(checks)==sample
computed={}
for name,values in [('strict_recall',recall),('distance_recall',distance)]:
 a=np.asarray(values);v=dict(mean=float(a.mean()),fraction_at_least_point9=float((a>=.9).mean()),queries_at_least_point9=int((a>=.9).sum()));assert summary[name]==v;computed[name]=v
result=dict(complete=True,queries=2000,freeze_sha256=FREEZE_SHA,summary_sha256=filehash(D/'summary.json'),audit_source_sha256=filehash(__file__),all_npz_positions_addresses_hashes_pass=True,all_top10_original_vectors_integer_distances_order_and_gt_pass=True,sampled_full_raw_queries=checks,sampled_full_raw_pass=True,plan_counts=dict(plans),max_routed_vectors=max_n,metrics=computed,elapsed_s=time.monotonic()-t0,scope='Independent CPU complete-only audit; no GPU API/context; all candidate positions/physicaladdresses and top10 data checked, full rawR20k ranking replayed on fixed sample only; no confirmation use')
temp=D/'independent_complete_audit.json.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(D/'independent_complete_audit.json');print(json.dumps(result,indent=2))
