"""All-size complete-only audit and old-cohort replay; remote CPU only."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,subprocess,sys,time,resource,signal
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
resource.setrlimit(resource.RLIMIT_CPU,(1800,1800))
signal.alarm(1800)
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=R/'t2i/bank_nested_scale_v1';leave=R/'t2i/bank_leave1024_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(p.read_text())
E=R/'baseline/evaluate_batches.py';L=R/'baseline/legacy_simulate.py'
assert sha(E)=='aef807a52022e39ff45c5faad18bf73f2efd5120b16889ba855ec02e450f74fd' and sha(L)=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
counter=P/'pagepair_counter_v1';complete=load(counter/'complete.json');assert complete['complete']
assert sha(counter/'counter/summary.json')==complete['summary_sha256'] and sha(counter/'counter/sampled_pairs.json')==complete['pair_sha256']
assembled=P/'assembled/counter_input_manifest.json';am=load(assembled)
for p,h in am['inputs'].items():assert sha(p)==h
base=R/'t2i/base_pca_control/base_local_pca.npy';assert sha(base)=='f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23'
old=np.load(base);order=np.argsort(old,kind='stable').reshape(2000000,5)
lm=load(leave/'manifest.json');cohorts={'heldout':Path(lm['traces']['holdout1024']['path']),'fit_reference':Path(lm['traces']['fit_reference1024']['path']),'old_public':R/'t2i/gpu_t2i_test_p256_r1024_b128_candidates.npz'}
assert sha(cohorts['heldout'])==lm['traces']['holdout1024']['sha256']
assert sha(cohorts['fit_reference'])==lm['traces']['fit_reference1024']['sha256']
assert sha(cohorts['old_public'])=='b092035de1c0423f7f7201f1cfe7aa5a4c962501f7ac93ad22c17f60fbc14738'
sizes={1024:(P/'small_fits/1024',P/'small_fits/1024/fit_trace.npz'),8192:(P/'small_fits/8192',P/'small_fits/8192/fit_trace.npz'),31744:(leave,Path(lm['traces']['fit31744']['path'])),126976:(P/'large_fit',Path(am['large_fit']['path']))}
# Gate every frozen map before opening a new evaluation output.
frozen={};maps={};fittraces={};checks={};sourcebindings={str(p):sha(p) for p in [Path(__file__),E,L,assembled,leave/'manifest.json',counter/'complete.json',counter/'counter/sampled_pairs.json',*cohorts.values()]}
for n,(d,tr) in sizes.items():
 f=load(d/'map_frozen.json');assert f['complete'] and sha(d/'manifest.json')==f['manifest_sha256']
 mp=d/('PCA_leave1024_trainedbank.npy' if n==31744 else 'trainedbank.npy');assert sha(mp)==f['map_sha256'] and sha(mp.with_suffix('.json'))==f['mapper_report_sha256']
 report=load(mp.with_suffix('.json'));assert report['train_queries']==n and report['train_sha256']==sha(tr) and report['layout_sha256']==sha(base)
 frozen[str(n)]=f;maps[n]=mp;fittraces[n]=tr;sourcebindings[str(mp)]=f['map_sha256'];sourcebindings[str(tr)]=sha(tr)
training=np.memmap(am['files']['train']['path'],dtype='<u4',mode='r',shape=(126976,1024));tqid=np.memmap(am['files']['train_query_ids']['path'],dtype='<u8',mode='r',shape=(126976,))
for name in ['train','train_query_ids']:assert sha(am['files'][name]['path'])==am['files'][name]['sha256']
heldqid=np.load(cohorts['heldout'])['query_ids'];fitrefqid=np.load(cohorts['fit_reference'])['query_ids'];reference_membership={}
for n in sizes:
 z=np.load(fittraces[n]);ids=z['ids'];qid=z['query_ids'];assert ids.shape==(n,1024) and len(np.unique(qid))==n and not np.intersect1d(qid,heldqid).size
 assert np.array_equal(np.sort(qid),np.sort(tqid[:n]))
 positions={int(v):i for i,v in enumerate(tqid[:n])}
 for lo in range(0,n,512):
  ranks=[positions[int(v)] for v in qid[lo:lo+512]];assert np.array_equal(ids[lo:lo+512],training[ranks])
 new=np.load(maps[n]);assert new.shape==(10000000,) and np.all(np.bincount(new,minlength=2000000)==5)
 phys=new[order[:,0]];assert np.array_equal(np.sort(phys),np.arange(2000000)) and np.all(new[order]==phys[:,None])
 touched=np.zeros(2000000,dtype=bool)
 for lo in range(0,n,256):touched[old[ids[lo:lo+256]].ravel()]=True
 assert np.array_equal(phys[~touched],np.flatnonzero(~touched)) and np.array_equal(np.bincount(phys[touched]%256,minlength=256),np.bincount(np.flatnonzero(touched)%256,minlength=256))
 checks[str(n)]=dict(exact_candidate_membership=True,heldout_disjoint=True,all_groupings_preserved=True,wholepage_permutation=True,quota_untouched=True,touched_pages=int(touched.sum()))
 reference_membership[str(n)]={'in_fit':int(np.isin(fitrefqid,qid).sum()),'reference_queries':1024}
O=P/'independent_curve_audit';assert not O.exists();O.mkdir();start=time.monotonic();means={};paired={};orders={}
for cohort,tr in cohorts.items():
 means[cohort]={};paired[cohort]={};orders[cohort]={};rows_by_map={}
 for label,mp in [('stripe',base)]+[(str(n),maps[n]) for n in sizes]:
  if label in ['stripe','31744']:
   p=leave/'independent_audit'/(cohort+('_stripe.json' if label=='stripe' else '_trained.json'));x=load(p)
  else:
   p=O/(cohort+'_'+label+'.json');subprocess.run([sys.executable,str(E),'--candidates',str(tr),'--layout',str(mp),'--batch','1','--output',str(p)],check=True);x=load(p)
  assert x['candidate_sha256']==sha(tr) and x['layout_sha256']==sha(mp) and len(x['rows'])==1024
  rows_by_map[label]=x['rows'];means[cohort][label]={k:float(np.mean([r[k] for r in x['rows']])) for k in ['pages','service_us','max_bank','lb_us']}
  means[cohort][label]['service_p95_us']=float(np.quantile([r['service_us'] for r in x['rows']],.95))
  layout=np.load(mp,mmap_mode='r');hh=hashlib.sha256()
  for q in np.load(tr)['ids']:
   pages=dict.fromkeys(map(int,layout[q]));hh.update(np.asarray([len(pages),*pages.keys()],dtype='<u4').tobytes())
  orders[cohort][label]=hh.hexdigest()
 for n in sizes:
  ref=rows_by_map['stripe'];current=rows_by_map[str(n)];assert [r['pages'] for r in ref]==[r['pages'] for r in current]
  delta=np.array([a['service_us']-b['service_us'] for a,b in zip(ref,current)]);mean=float(delta.mean());err=float(1.96*delta.std(ddof=1)/np.sqrt(1024))
  paired[cohort][str(n)]=dict(stripe_minus_trained_us=mean,descriptive_normal95=[mean-err,mean+err],relative_saving_percent=100*mean/means[cohort]['stripe']['service_us'])
for p,h in sourcebindings.items():assert sha(p)==h
result=dict(complete=True,source_sha256=sha(__file__),counter_summary_sha256=complete['summary_sha256'],checks=checks,maps={str(n):sha(mp) for n,mp in maps.items()},means=means,paired=paired,fit_reference_membership=reference_membership,ordered_request_sha256=orders,frozen=frozen,elapsed_seconds=time.monotonic()-start,scope='Single frozen training-size curve on exposed development cohorts. Reference membership varies by size. Same-page group invariance; no seed/parameter selection or reserved candidate/quality access; model not E2E.')
with (O/'summary.json').open('x') as f:json.dump(result,f,indent=2)
print('COMPLETE',str(O/'summary.json'),flush=True)
