"""Complete-only independent actual-serving/quality join; remote CPU metadata only."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import json,hashlib,socket,resource,time
from pathlib import Path
import numpy as np
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def terminal(directory):
 c=directory/'complete.json';t=load(directory.with_name(directory.name+'_watchdog')/'terminal.json');z=load(c)
 assert z['complete'] and t['complete'] and t['returncode']==0 and t['complete_sha256']==sha(c) and t['freeze_sha256']==z['freeze_sha256'];return z

def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z*((p*(1-p)/n+z*z/(4*n*n))**.5)/den;return [mid-half,mid+half]
def main():
 assert socket.gethostname()=='kexin-server';resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,)*2)
 D=O/'strong_policy_test_grid_join_v1';assert not D.exists()
 sd=O/'strong_policy_test_grid_v1';ad=O/'strong_policy_test_audit_v1';ed=O/'strong_policy_test_extract_v1'
 s=terminal(sd);a=terminal(ad);e=terminal(ed);mp=O/'adaptive_policy_membership_v1/manifest.json';bp=O/'adaptive_policy_fit_v1/policy_frozen.json';m=load(mp);bundle=load(bp)
 assert sha(bp)=='f71959b4ae91c25ed9dba42b5ddd6230b636e356637f83814204abb882b1139f'==s['policy_bundle_sha256']
 ids=m['test_ids'];assert len(ids)==len(set(ids))==512 and s['query_ids']==a['query_ids']==e['query_ids']==ids
 assert sha(sd/'rows.jsonl')==s['rows_sha256'] and sha(ed/'rows.jsonl')==e['rows_sha256']
 sources=[Path(__file__),mp,bp,sd/'complete.json',sd/'rows.jsonl',ad/'complete.json',ed/'complete.json',ed/'rows.jsonl']
 for d in (sd,ad,ed):sources.append(d.with_name(d.name+'_watchdog')/'terminal.json')
 devpath=O/'strong_policy_development_audit_v1/complete.json';sources.append(devpath);dev=load(devpath);assert dev['complete'] and dev['query_ids']==m['train_ids']+m['calibration_ids']
 devq={(v['qid'],v['R']):v['hits'] for v in dev['rows']};calibration_fixed={}
 for k in (20000,50000,100000):
  h=np.array([devq[qi,k] for qi in m['calibration_ids']]);calibration_fixed[str(k)]=dict(queries=len(h),mean_recall=float(h.mean()/10),good_fraction=float((h>=9).mean()),quality_gate=bool(h.mean()>=9.5-1e-12 and (h>=9).mean()>=.9-1e-12))
 bindings={str(p):sha(p) for p in sources};D.mkdir();(D/'inputs.json').write_text(json.dumps(bindings,indent=2))
 sr=[json.loads(v) for v in (sd/'rows.jsonl').read_text().splitlines()];er=[json.loads(v) for v in (ed/'rows.jsonl').read_text().splitlines()];qm={(v['qid'],v['R']):v for v in a['rows']};assert len(qm)==1536
 rng=np.random.default_rng(20261202);boot=rng.integers(0,512,size=(10000,512));out={};per=[];arrays={}
 def ci(values):return np.quantile(np.asarray(values)[boot].mean(1),[.025,.975]).tolist()
 def stats(h,p,hbf,choice):
  total=p+hbf;good=h>=9;return dict(mean_recall=float(h.mean()/10),mean_recall_descriptive_bootstrap95=ci(h/10),fraction_recall_at_least_09=float(good.mean()),fraction_wilson95=wilson(int(good.sum()),512),quality_gate=bool(h.mean()>=9.5-1e-12 and good.mean()>=.9-1e-12),R_counts={str(k):int((choice==k).sum()) for k in sorted(set(choice))},producer_mean_us=float(p.mean()),producer_p95_us=float(np.quantile(p,.95)),hbf_mean_us=float(hbf.mean()),conditional_mean_us=float(total.mean()),conditional_p95_us=float(np.quantile(total,.95)),conditional_p99_us=float(np.quantile(total,.99)))
 assert s['measured_policies']==['fixed_20000','fixed','fixed_100000','n_only','laet_transfer','confidence']
 for name in s['measured_policies']:
  h=[];p=[];hbf=[];choices=[]
  for qi in ids:
   rr=[v for v in sr if v['qid']==qi and v['policy']==name];assert len(rr)==3 and {v['repeat'] for v in rr}=={0,1,2} and len({v['R'] for v in rr})==1
   k=rr[0]['R'];q=qm[qi,k];assert all(v['positions_sha256']==q['positions_sha256'] for v in rr)
   prod=float(np.median([v['closed_loop_producer_us'] for v in rr]));h.append(q['hits']);p.append(prod);hbf.append(q['hbf_service_us']);choices.append(k)
   per.append(dict(qid=qi,policy=name,R=k,hits=q['hits'],producer_us=prod,hbf_us=q['hbf_service_us'],conditional_us=prod+q['hbf_service_us']))
  h,p,hbf,choices=map(np.asarray,(h,p,hbf,choices));out[name]=stats(h,p,hbf,choices);arrays[name]=p+hbf
 pass_means={};pass_pairs={}
 for name in out:
  pass_means[name]=[]
  for rep in range(3):
   rr=[v for v in sr if v['policy']==name and v['repeat']==rep];assert len(rr)==512
   pass_means[name].append(dict(repeat=rep,producer_mean_us=float(np.mean([v['closed_loop_producer_us'] for v in rr])),conditional_mean_us=float(np.mean([v['closed_loop_producer_us']+qm[v['qid'],v['R']]['hbf_service_us'] for v in rr]))))
  if name!='fixed':
   pass_pairs[name]=[]
   for rep in range(3):
    fr={v['qid']:v for v in sr if v['policy']=='fixed' and v['repeat']==rep};pr={v['qid']:v for v in sr if v['policy']==name and v['repeat']==rep}
    delta=np.array([fr[q]['closed_loop_producer_us']+qm[q,fr[q]['R']]['hbf_service_us']-pr[q]['closed_loop_producer_us']-qm[q,pr[q]['R']]['hbf_service_us'] for q in ids])
    pass_pairs[name].append(dict(repeat=rep,fixed_minus_policy_mean_us=float(delta.mean()),descriptive_query_paired_bootstrap95=ci(delta)))
 comparisons={}
 for name in out:
  if name=='fixed':continue
  delta=arrays['fixed']-arrays[name];comparisons[name]=dict(fixed_minus_policy_mean_us=float(delta.mean()),descriptive_paired_bootstrap95=ci(delta),percent_of_fixed_mean=float(delta.mean()/arrays['fixed'].mean()*100),valid_quality_comparison=bool(out['fixed']['quality_gate'] and out[name]['quality_gate']))
 static_names=['fixed_20000','fixed','fixed_100000']
 static_qualified=[n for n in static_names if out[n]['quality_gate']]
 best_static=min(static_qualified,key=lambda n:out[n]['conditional_mean_us']) if static_qualified else None
 best_static_pairs={}
 if best_static is not None:
  for name in ('n_only','laet_transfer','confidence'):
   delta=arrays[best_static]-arrays[name]
   passes=[]
   for rep in range(3):
    fr={v['qid']:v for v in sr if v['policy']==best_static and v['repeat']==rep};pr={v['qid']:v for v in sr if v['policy']==name and v['repeat']==rep}
    d=np.array([fr[q]['closed_loop_producer_us']+qm[q,fr[q]['R']]['hbf_service_us']-pr[q]['closed_loop_producer_us']-qm[q,pr[q]['R']]['hbf_service_us'] for q in ids])
    passes.append(dict(repeat=rep,best_static_minus_policy_mean_us=float(d.mean()),descriptive_paired_bootstrap95=ci(d)))
   best_static_pairs[name]=dict(best_static_minus_policy_mean_us=float(delta.mean()),descriptive_paired_bootstrap95=ci(delta),same_pass=passes,valid_quality_comparison=bool(out[name]['quality_gate']))
 separate={}
 for k in (20000,50000,100000):
  h=[];p=[];hbf=[]
  for qi in ids:
   rr=[v for v in er if v['qid']==qi and v['R']==k];assert len(rr)==3 and {v['repeat'] for v in rr}=={0,1,2};q=qm[qi,k];assert all(v['positions_sha256']==q['positions_sha256'] for v in rr)
   h.append(q['hits']);p.append(np.median([v['wall_us'] for v in rr]));hbf.append(q['hbf_service_us'])
  separate[str(k)]=stats(np.array(h),np.array(p),np.array(hbf),np.full(512,k))
 qualified=[k for k,v in separate.items() if v['quality_gate']]
 result=dict(complete=True,query_units=512,input_sha256=bindings,policy_bundle_sha256=sha(bp),policies=out,previous_calibration_fixed_quality=calibration_fixed,hindsight_best_same_run_static=best_static,same_run_best_static_comparisons=best_static_pairs,per_pass_means=pass_means,same_pass_paired_comparisons=pass_pairs,invalid_policies=[n for n,v in out.items() if not v['quality_gate']],paired_comparisons=comparisons,separate_fixed_extraction=separate,hindsight_best_qualified_fixed_extraction_R=min(qualified,key=lambda k:separate[k]['conditional_mean_us']) if qualified else None,scope='Actual per-query median-of-three closed-loop producer + cold fullpage HBF model. Excludes common routing, raw rerank, physical HBF and queueing. Not E2E. Policy-disjoint benchmark-informed test, not pristine. Three passes show temporal drift; intervals conditional on measured passes, no hardware-clock-control claim. Intervals descriptive; no established IID population guarantee. Six-way same-run static controls are primary comparison; retrospectively best static is not a prospectively selected deployment. Separate fixed extraction is auxiliary and not substituted. Earlier state oracle uses its own fixed costmatrix, not remeasured here.')
 assert all(sha(p)==h for p,h in bindings.items());(D/'per_query.json').write_text(json.dumps(per));(D/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
