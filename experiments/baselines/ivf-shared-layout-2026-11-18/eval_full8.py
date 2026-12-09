"""Frozen 2000 validation only, actual audited full8B codes; no confirmation path."""
import socket,os
assert socket.gethostname()=='kexin-server'
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,faiss,json,time,hashlib,mmap,resource
R=Path('resident8');B=Path('/data/bigann1b-gate');P=Path('resident6/pq8bit');faiss.omp_set_num_threads(2)
complete=json.loads((R/'full_pq8x8_complete.json').read_text());audit=json.loads((R/'full8_complete_audit.json').read_text());assert complete['complete'] and complete['vectors_done']==complete['expected_vectors']==1000000000;assert audit['exact_parity'] and audit['immutable_sources_pass'] and audit['sampled_cells']==256
pq_owner=faiss.read_ProductQuantizer(str(P/'pq8x8.faiss'));book=np.load(P/'centroids_canonical.npy').copy();assert np.array_equal(book.ravel(),faiss.vector_to_array(pq_owner.centroids));assert hashlib.sha256(book.tobytes()).hexdigest()==complete['canonical_centroid_sha256']==audit['canonical_centroid_sha256'];assert np.isfinite(book).all()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(B/'imi-layout.npz')==complete['layout_sha256'];assert sha(B/'imi-centers.npz')==complete['centers_sha256'];assert sha(P/'pq8x8.faiss')==complete['codebook_sha256']
m=np.load(B/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];coarse=np.load(B/'imi-centers.npz')['centers'];norm=(coarse**2).sum(2);starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
files=[R/f'full_pq8x8_file{d}.bin' for d in (0,1)];codes=[]
for d,p in enumerate(files):assert p.stat().st_size==int(starts[d][-1])*8;assert sha(p)==audit['file_sha256'][p.name];codes.append(np.memmap(p,'u1','r').reshape(-1,8))
raw=[]
for source in complete['sources']:
 p=Path(source['path']);assert p.stat().st_size==source['bytes'] and p.stat().st_mtime_ns==source['mtime_ns'];v=np.memmap(p,'u1','r');assert hashlib.sha256(v[:1048576]).hexdigest()==source['first1MiB_sha256'];raw.append(v)
dtype=np.dtype([('id','<u4'),('v','u1',128)]);queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(2000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(2000,100));base=np.memmap(B/'base.bin','u1','r',offset=8,shape=(1000000000,128));base._mmap.madvise(mmap.MADV_RANDOM)
qids=np.arange(2000,dtype='<i8');widths=[2000,5000,10000,20000]
frozen_routes=np.load('resident6/validation2000_routes.npz');assert np.array_equal(frozen_routes['query_ids'],qids)
config=dict(frozen_routes_sha256=sha('resident6/validation2000_routes.npz'),source_sha256=sha(__file__),query_ids_sha256=hashlib.sha256(qids.tobytes()).hexdigest(),validation_query_bytes_sha256=hashlib.sha256(queries.tobytes()).hexdigest(),validation_gt_bytes_sha256=hashlib.sha256(gt.tobytes()).hexdigest(),complete_sha256=sha(R/'full_pq8x8_complete.json'),audit_sha256=sha(R/'full8_complete_audit.json'),canonical_centroid_sha256=complete['canonical_centroid_sha256'],code_file_sha256=audit['file_sha256'],widths=widths,nprobe=317,candidate_tie_rule='CPU FP32 ADC then routed position',exact_tie_rule='integer L2 then original vector ID',cap='min(requested,N)',quality_gate={'mean_recall':.95,'fraction_recall_ge90':.90},confirmation_access=False)
path=R/'full8_validation.json'
if path.exists():
 out=json.loads(path.read_text());assert out['config']==config
else:out=dict(scope='Actual audited full1B PQ8x8 files; fixed2000 validation IDs0..1999; no training/routing change; no GPU measurement or confirmation',config=config,queries=[])
done={x['qid'] for x in out['queries']};assert len(done)==len(out['queries']);assert done.issubset(set(map(int,qids)))
(R/'full8_validation_membership.json').write_text(json.dumps(dict(split='validation',query_ids=qids.tolist(),ids_sha256=config['query_ids_sha256']),indent=2))
def choose(score,k):
 k=min(k,len(score));t=np.partition(score,k-1)[k-1];less=np.flatnonzero(score<t);r=np.r_[less,np.flatnonzero(score==t)[:k-len(less)]];assert len(r)==k;return np.sort(r)
for qi0 in qids:
 qi=int(qi0)
 if qi in done:continue
 t=time.monotonic();q=queries[qi].astype('f4');d=[norm[h]-2*coarse[h]@q[h*64:(h+1)*64] for h in (0,1)];dist=(d[0][:,None]+d[1][None,:]).ravel();cells=np.argpartition(dist,316)[:317];assert np.array_equal(cells,frozen_routes['probes'][qi]);ends=np.r_[0,np.cumsum(counts[cells])];n=int(ends[-1]);scores=np.empty(n,'f4')
 for j,c0 in enumerate(cells):
  c=int(c0);begin=int(starts[c%2][c//2]);num=int(counts[c]);packed=codes[c%2][begin:begin+num];center=np.r_[coarse[0,c//1024],coarse[1,c%1024]];table=np.square(book-(q-center).reshape(8,1,16)).sum(2);s=np.zeros(num,'f4')
  for sub in range(8):s+=table[sub,packed[:,sub]]
  scores[ends[j]:ends[j+1]]=s
 assert np.isfinite(scores).all();threshold=int(np.square(base[gt[qi,9]].astype('i4')-queries[qi].astype('i4')).sum());row=dict(qid=qi,routed_vectors=n,models={},tieaware={},pages={},actual_candidates={},gt_distance_threshold=threshold)
 for requested in widths:
  selected=choose(scores,requested);ci=np.searchsorted(ends,selected,side='right')-1;local=selected-ends[ci];ids=np.empty(len(selected),'u4');exact=np.empty(len(selected),'i4');addresses=np.empty(len(selected),'i8')
  for j in np.unique(ci):
   mask=ci==j;c=int(cells[j]);off=int(offsets[c])*4096;records=raw[c%2][off:off+int(counts[c])*132].view(dtype)[local[mask]];ids[mask]=records['id'];exact[mask]=np.square(records['v'].astype('i4')-queries[qi].astype('i4')).sum(1);addresses[mask]=(c%2)*(1<<50)+off+local[mask]*132
  best=np.lexsort((ids,exact))[:10];key=str(requested);row['models'][key]=float(np.isin(ids[best],gt[qi,:10]).mean());row['tieaware'][key]=float((exact[best]<=threshold).mean());pg=addresses//4096;cross=addresses%4096+132>4096;row['pages'][key]=int(len(np.unique(np.r_[pg,pg[cross]+1])));row['actual_candidates'][key]=len(selected)
 row['seconds']=time.monotonic()-t;row['max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;out['queries'].append(row);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(path)
 for v in raw:v._mmap.madvise(mmap.MADV_DONTNEED)
 print(json.dumps(row),flush=True)
summary={'queries':len(out['queries']),'config':config,'results':{}}
assert len(out['queries'])==2000 and {r['qid'] for r in out['queries']}==set(range(2000))
for k in map(str,widths):
 a=np.array([r['models'][k] for r in out['queries']]);b=np.array([r['tieaware'][k] for r in out['queries']]);summary['results'][k]=dict(strict_mean=float(a.mean()),strict_fraction_ge90=float((a>=.9).mean()),distance_mean=float(b.mean()),distance_fraction_ge90=float((b>=.9).mean()),passes_both=bool(a.mean()>=.95 and (a>=.9).mean()>=.9),mean_raw_pages=float(np.mean([r['pages'][k] for r in out['queries']])))
(R/'full8_validation_summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
