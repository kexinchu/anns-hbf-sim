"""Read-only exact raw validation helper. Only frozen validation IDs 0..1999."""
from pathlib import Path
import socket,hashlib,json,time,mmap
import numpy as np
assert socket.gethostname()=='kexin-server'
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');BASE=Path('/data/bigann1b-gate')
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
class RawValidation2000:
 def __init__(self):
  self.complete=json.loads((ROOT/'resident8/full_pq8x8_complete.json').read_text());self.audit=json.loads((ROOT/'resident8/full8_complete_audit.json').read_text());assert self.complete['complete'] and self.complete['vectors_done']==1000000000 and self.audit['exact_parity']
  assert digest(BASE/'imi-layout.npz')==self.complete['layout_sha256'];self.layout=np.load(BASE/'imi-layout.npz');self.counts=self.layout['counts'];self.offsets=self.layout['offsets'];self.routes=np.load(ROOT/'resident6/validation2000_routes.npz');assert np.array_equal(self.routes['query_ids'],np.arange(2000))
  self.queries=np.memmap(BASE/'query.bin','u1','r',offset=8,shape=(2000,128));self.gt=np.memmap(BASE/'gt.bin','<u4','r',offset=8,shape=(2000,100));self.base=np.memmap(BASE/'base.bin','u1','r',offset=8,shape=(1000000000,128));self.base._mmap.madvise(mmap.MADV_RANDOM)
  self.expected=json.loads((ROOT/'resident8/full8_validation_summary.json').read_text())['config'];self.input_files={}
  for name,header in [('query.bin',[10000,128]),('gt.bin',[10000,100]),('base.bin',[1000000000,128])]:
   path=BASE/name;observed=np.fromfile(path,dtype='<u4',count=2).tolist();assert observed==header;self.input_files[name]=dict(path=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,header=observed)
  self.sources=self.complete['sources'];self.raw=[np.memmap(x['path'],'u1','r') for x in self.sources];self.dtype=np.dtype([('id','<u4'),('v','u1',128)]);self.verify_sources()
  self.provenance=dict(helper_sha256=digest(__file__),routes_sha256=digest(ROOT/'resident6/validation2000_routes.npz'),layout_sha256=self.complete['layout_sha256'],query_ids_sha256=hashlib.sha256(np.arange(2000,dtype='<i8').tobytes()).hexdigest(),validation_query_bytes_sha256=hashlib.sha256(self.queries.tobytes()).hexdigest(),validation_gt_bytes_sha256=hashlib.sha256(self.gt.tobytes()).hexdigest(),raw_sources=self.sources,query_gt_base_stats_headers=self.input_files,frozen_cpu_config_sha256=digest(ROOT/'resident8/full8_validation_summary.json'),exact_tie_rule='integer squared L2 then original vector ID',allowed_query_ids='0..1999 only',cpu_quality_reuse=False)
 def verify_sources(self,full=True):
  for src,raw in zip(self.sources,self.raw):
   p=Path(src['path']);assert p.stat().st_size==src['bytes'] and p.stat().st_mtime_ns==src['mtime_ns'];
   if full:assert hashlib.sha256(raw[:1048576]).hexdigest()==src['first1MiB_sha256']
  for name,info in self.input_files.items():
   p=Path(info['path']);assert p.stat().st_size==info['bytes'] and p.stat().st_mtime_ns==info['mtime_ns'];assert np.fromfile(p,dtype='<u4',count=2).tolist()==info['header']
  if full:
   assert hashlib.sha256(self.queries.tobytes()).hexdigest()==self.expected['validation_query_bytes_sha256'];assert hashlib.sha256(self.gt.tobytes()).hexdigest()==self.expected['validation_gt_bytes_sha256'];assert digest(ROOT/'resident6/validation2000_routes.npz')==self.expected['frozen_routes_sha256']
 def evaluate(self,qid,positions,cells,ends,requested_width=20000):
  t=time.monotonic();self.verify_sources(full=False);qid=int(qid);assert 0<=qid<2000 and requested_width==20000
  pos=np.asarray(positions);assert pos.ndim==1 and pos.dtype.kind in 'iu';pos=pos.astype('i8');cells=np.asarray(cells);ends=np.asarray(ends);assert np.array_equal(cells,self.routes['probes'][qid]);assert np.array_equal(ends,np.r_[0,np.cumsum(self.counts[cells])]);n=int(ends[-1]);assert len(pos)==min(requested_width,n);assert len(np.unique(pos))==len(pos) and pos.min()>=0 and pos.max()<n
  group=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[group];ids=np.empty(len(pos),'u4');exact=np.empty(len(pos),'i4');addresses=np.empty(len(pos),'i8');q=self.queries[qid].astype('i4')
  for j in np.unique(group):
   mask=group==j;c=int(cells[j]);off=int(self.offsets[c])*4096;records=self.raw[c%2][off:off+int(self.counts[c])*132].view(self.dtype)[local[mask]];ids[mask]=records['id'];exact[mask]=np.square(records['v'].astype('i4')-q).sum(1);addresses[mask]=(c%2)*(1<<50)+off+local[mask]*132
  assert np.all(ids<1000000000) and len(np.unique(ids))==len(ids);best=np.lexsort((ids,exact))[:10];threshold=int(np.square(self.base[self.gt[qid,9]].astype('i4')-q).sum());pages=addresses//4096;cross=addresses%4096+132>4096
  row=dict(qid=qid,routed_vectors=n,requested_R=requested_width,actual_R=len(pos),strict_recall=float(np.isin(ids[best],self.gt[qid,:10]).mean()),distance_recall=float((exact[best]<=threshold).mean()),gt_distance_threshold=threshold,raw_pages=int(len(np.unique(np.r_[pages,pages[cross]+1]))),positions_i64_sha256=hashlib.sha256(pos.astype('<i8').tobytes()).hexdigest(),selected_original_ids_sha256=hashlib.sha256(ids.astype('<u4').tobytes()).hexdigest(),top10_original_ids=ids[best].tolist(),top10_squared_l2=exact[best].tolist(),raw_validation_seconds=time.monotonic()-t)
  for raw in self.raw:raw._mmap.madvise(mmap.MADV_DONTNEED)
  return row,addresses
