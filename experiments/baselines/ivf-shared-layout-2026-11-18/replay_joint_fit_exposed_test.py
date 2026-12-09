"""Complete-only, frozen old-test replay. Execute on cloudsys01, never locally."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import hashlib,json,socket,sys,time
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
D=R/'joint_fit_control_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2)
summary=json.loads((D/'summary.json').read_text());assert summary['complete'] is True
assert set(summary['arms'])=={'B','C','J'}
frozen={D/'summary.json':sha(D/'summary.json')}
for a in 'BCJ':
 p=D/a/'independent_audit.json';audit=json.loads(p.read_text())
 assert audit['complete'] is True and audit==summary['arms'][a]
 frozen[p]=sha(p)
 p=D/a/'adapter/final_map.u32';assert sha(p)==audit['map_sha256'];frozen[p]=sha(p)
 p=D/a/'adapter/result.json';assert sha(p)==audit['adapter_summary_sha256'];frozen[p]=sha(p)
trace=R/'t2i/gpu_t2i_test_p256_r1024_b128_candidates.npz'
assert sha(trace)=='b092035de1c0423f7f7201f1cfe7aa5a4c962501f7ac93ad22c17f60fbc14738'
model=R/'baseline/legacy_simulate.py';evaluator=R/'baseline/evaluate_batches.py'
assert sha(model)=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
assert sha(evaluator)=='aef807a52022e39ff45c5faad18bf73f2efd5120b16889ba855ec02e450f74fd'
frozen.update({trace:sha(trace),model:sha(model),evaluator:sha(evaluator)})
O=D/'exposed_test_replay_v1';assert not O.exists();O.mkdir()
save(O/'manifest.json',dict(source_sha256=sha(Path(__file__)),inputs={str(p):h for p,h in frozen.items()},scope='Existing exposed 1024 GPU batch128 candidates; no fitting, new confirmation, checkpoint selection, or E2E.'))
sys.path.insert(0,str(R/'baseline'));from legacy_simulate import simulate
ids=np.load(trace)['ids'];assert ids.shape==(1024,1024)
results={};training={};ordered_request_hashes={}
for a in 'BCJ':
 layout=np.memmap(D/a/'adapter/final_map.u32',dtype='<u4',mode='r');assert layout.shape==(10000000,)
 assert np.all(np.bincount(layout,minlength=2000000)==5)
 rows=[];orderhash=hashlib.sha256()
 for i,row in enumerate(ids):
  q={int(page):4096 for page in layout[row]}
  orderhash.update(np.asarray([len(q),*q.keys()],dtype='<u4').tobytes())
  r=simulate([q],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32)
  assert r['senses']==len(q) and r['bytes']==4096*len(q)
  rows.append(dict(start=i,uncoalesced_pages=len(q),**r))
 results[a]=rows;save(O/(a+'_test_hbf.json'),dict(rows=rows,map_sha256=summary['arms'][a]['map_sha256'],candidate_sha256=sha(trace)))
 training[a]=json.loads((D/a/'adapter/result.json').read_text())
 ordered_request_hashes[a]=orderhash.hexdigest()
 training[a]['final_changed_records_percent']=100.*training[a]['final_changed_record_physical_pages']/10000000
 training[a]['retained_query_coverage_percent']=100.*training[a]['retained_change_query_coverage']/32768
 print('REPLAY_COMPLETE',a,flush=True)
refs=R/'t2i/t_bank_refit_v1/independent_audit'
refhashes={'PCA':'813babd98779d10050940980b9748c5629dd2147af7be2be08a9dc832358c966','SET':'4075e7d246c27a85983fed79cf15f025c5841a48a930f117f546ec21fc0a9e17','metric':'c2a1653e96cc9f100bcf8b5965734beee2d186e93a976d698f8bfa1395b9a356'}
reference_artifacts={}
for a,h in refhashes.items():
 p=refs/(a+'_test_hbf.json');z=json.loads(p.read_text())
 assert z['candidate_sha256']==sha(trace) and z['layout_sha256']==h and z['batch']==1 and z['shape']==[1024,1024]
 assert len(z['rows'])==1024 and [r['start'] for r in z['rows']]==list(range(1024))
 results[a]=z['rows'];reference_artifacts[a]=dict(path=str(p),sha256=sha(p),layout_sha256=h)
 refmap=Path(z['layout']);assert sha(refmap)==h
 layout=np.load(refmap,mmap_mode='r');orderhash=hashlib.sha256()
 for row in ids:
  q=dict.fromkeys(map(int,layout[row]));orderhash.update(np.asarray([len(q),*q.keys()],dtype='<u4').tobytes())
 ordered_request_hashes[a]=orderhash.hexdigest()
 reference_artifacts[a]['request_order_scope']='Reconstructed from frozen layout and candidate order; historical replay source is the frozen evaluate_batches.py.'
means={a:{k:float(np.mean([r[k] for r in rows])) for k in ['pages','service_us','max_bank','lb_us']} for a,rows in results.items()}
paired={}
for left,right in [('PCA','B'),('PCA','C'),('PCA','J'),('C','J')]:
 paired[left+' minus '+right]={}
 for k in ['pages','service_us','max_bank']:
  delta=np.array([x[k]-y[k] for x,y in zip(results[left],results[right])]);m=float(delta.mean());se=float(delta.std(ddof=1)/np.sqrt(len(delta)))
  paired[left+' minus '+right][k]=dict(mean=m,descriptive_normal95=[m-1.96*se,m+1.96*se],positive=int((delta>0).sum()),negative=int((delta<0).sum()),zero=int((delta==0).sum()))
for p,h in frozen.items():assert sha(p)==h
save(O/'summary.json',dict(complete=True,means=means,paired=paired,training=training,references=reference_artifacts,ordered_request_sha256=ordered_request_hashes,scope='Fixed candidate-restricted development arms on previously exposed test. Positive paired difference favors right arm; descriptive paired normal intervals are not a fresh-generalization guarantee. Finite work does not establish global FM convergence. Proxy fit score and cold all-ready fullpage modeled service only; no raw scoring/producer/E2E claim.'))
print('COMPLETE',str(O/'summary.json'),flush=True)
