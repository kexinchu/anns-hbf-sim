"""Post-run remote CPU audit; never run during a formal timing window."""
import argparse,hashlib,json,socket,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
assert socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');d=Path(a.out)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
s=json.loads((d/'summary.json').read_text());g=json.loads((r/'shared-ip48-cal48-002/summary.json').read_text())
assert s['complete'] and s['queries']==[4608,8704] and s['configuration']==g['configuration'] and s['identity']==g['identity']
assert s['qualification_sha256']==sha(r/'shared-ip48-cal48-002/summary.json')
answers=np.load(d/'answers.npy',allow_pickle=False);assert answers.shape==(3,4096,10)
gtpath=r/'gt32m_cuvs/strict_gt_ids_8704.npy';assert sha(gtpath)=='06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599'
gt=np.load(gtpath,mmap_mode='r')[4608:8704]
dm=json.loads((r/'dataset32m_manifest.json').read_text())
assert sha(r/'dataset32m_manifest.json')==s['identity']['dataset_manifest_sha256']
assert dm['base_sha256']==s['identity']['base_sha256'] and dm['query_sha256']==s['identity']['query_sha256']
def fbin(path):
 with open(path,'rb') as f:n,dim=struct.unpack('<II',f.read(8))
 assert dim==512;return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,dim))
raw=fbin(dm['base_path']);queries=fbin(dm['query_path'])
records={(x['rep'],x['query']):x for x in s['records']}
assert len(records)==3*32 and set(records)=={(rep,q) for rep in range(3) for q in range(4608,8704,128)}
quality=[];timing=[];worst_order_reversal=0.;coverage_gaps=[];file_hashes={}
for rep in range(3):
 hits=[];candidate_hits=[];walls=[]
 for start in range(4608,8704,128):
  file=d/f'candidates-r{rep}-q{start}.npz';z=np.load(file,allow_pickle=False)
  ids=z['ids'];ans=z['answer'];approx=z['raw_approx'];assert ids.shape==(128,32768) and ans.shape==(128,10) and approx.shape==ids.shape
  assert np.issubdtype(ids.dtype,np.integer) and ((ids>=0)&(ids<32000000)).all() and np.isfinite(approx).all()
  assert np.array_equal(ans,answers[rep,start-4608:start-4608+128])
  for j,row in enumerate(ids):
   assert len(np.unique(row))==32768 and len(np.unique(ans[j]))==10 and np.isin(ans[j],row).all()
   target=gt[start-4608+j];hits.append(int(np.isin(ans[j],target).sum()));candidate_hits.append(int(np.isin(target,row).sum()))
   delta=np.asarray(raw[ans[j]],dtype=np.float64)-np.asarray(queries[start+j],dtype=np.float64)
   distances=np.einsum('ij,ij->i',delta,delta);worst_order_reversal=max(worst_order_reversal,float(np.maximum(0,-np.diff(distances)).max()))
  m=records[(rep,start)]['memory'];assert m['shared_device_peak']<=1984<<20 and m['physical_sample_delta_from_initial_context']<=2<<30 and m['shared_pinned_host_current']<=16<<30
  walls.append(records[(rep,start)]['service_wall_ns']);file_hashes[file.name]=sha(file)
 recall=float(np.mean(hits)/10);assert abs(recall-s['quality'][rep]['recall'])<1e-12
 quality.append(dict(rep=rep,recall=recall,candidate_coverage=float(np.mean(candidate_hits)/10)))
 coverage_gaps.append(int(np.sum(np.array(candidate_hits)-np.array(hits))))
 timing.append(dict(rep=rep,service_seconds=sum(walls)/1e9,mean_batch_ms=float(np.mean(walls))/1e6,median_batch_ms=float(np.median(walls))/1e6,effective_service_queries_per_second=4096/(sum(walls)/1e9)))
assert worst_order_reversal<=2e-6,'Returned scores have material FP64 order reversal'
report=dict(complete=True,independent_cpu_audit_passed=True,quality_pass=all(x['recall']>=.96 for x in quality),quality=quality,timing=timing,candidate_gt_hits_not_in_final=coverage_gaps,max_final_fp64_order_reversal=worst_order_reversal,summary_sha256=sha(d/'summary.json'),answers_sha256=sha(d/'answers.npy'),candidate_file_sha256=file_hashes,limitations=['Actual CPU-backed service wall, not HBF latency','Effective service rate excludes inter-batch artifact/audit gaps; not sustained whole-loop throughput','Full candidate CPU distance/top-k verified in calibration warmup; independent test checks all IDs/coverage and final-vector FP64 order, not full-R test distance recomputation','Timing eligibility additionally requires exclusive-window and foreign-guard evidence; allocator/physical checks are sampled','Pinned-host counter is current allocated bytes, not independently sampled peak; endpoint uses fixed staging buffers'])
(d/'independent_cpu_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='candidate_file_sha256'}))
