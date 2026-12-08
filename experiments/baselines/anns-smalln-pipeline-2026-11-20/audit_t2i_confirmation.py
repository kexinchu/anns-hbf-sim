"""Independent NumPy CPU audit, completed T2I confirmation only."""
from pathlib import Path
import json,hashlib,datetime
import numpy as np
P=Path(__file__).resolve().parent;D=P/'t2i';OLD=P.parent/'anns-distance-shapes-2026-11-19/t2i'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
j=json.loads((D/'confirm.json').read_text());t=json.loads((D/'tuning.json').read_text());f=json.loads((D/'frozen.json').read_text());s=json.loads((D/'summary.json').read_text());inp=np.load(OLD/'evaluation_inputs.npz');gt=inp['gt'];sizes=inp['sizes'];assert len(gt)==2048 and len(j['rows'])==270 and s['confirm_complete']
assert j['choices']==f==t['choices'];report=dict(pass_status=True,cpu_only=True,audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script_sha256=sha(__file__),inputs_sha256=sha(OLD/'evaluation_inputs.npz'),confirm_sha256=sha(D/'confirm.json'),tuning_sha256=sha(D/'tuning.json'),frozen_sha256=sha(D/'frozen.json'),summary_sha256=sha(D/'summary.json'),rows=[],outputs=[],sources=[],limitations=[])
seen=set();total=0;routeschecked=set()
for B in (128,1024):
 c=f[str(B)];labels=['grouped_fast',c['cublas'],c['old_fused'],'cut_sep','cut_fused']
 for fuse,key in [(False,'cut_sep'),(True,'cut_fused')]:
  trials={}
  for r in t['rows']:
   if r['batch']==B and 'spec' in r and r['spec'][1]==fuse:trials.setdefault(tuple(r['spec']),[]).append(r['wall_ms'])
  assert len(trials)==(24 if not fuse else 12) and all(len(v)==2 for v in trials.values())
  best=min(trials,key=lambda v:np.median(trials[v]));assert list(best)==c[key],(B,key,best,c[key])
 for key,allowed in [('cublas',['cublas_mw512','cublas_mw1024']),('old_fused',['fused8','fused16','fused32'])]:
  trials={label:[r['wall_ms'] for r in t['rows'] if r['batch']==B and r.get('label')==label] for label in allowed};assert all(len(v)==2 for v in trials.values());assert min(trials,key=lambda v:np.median(trials[v]))==c[key]
 for label in labels:
  rr=sorted([r for r in j['rows'] if r['batch']==B and r['label']==label],key=lambda r:(r['repeat'],r['lo']));assert len(rr)==3*2048//B
  for r in rr:
   rep,lo=r['repeat'],r['lo'];key=(B,label,rep,lo);assert key not in seen and rep in (0,1,2) and lo in range(0,2048,B);seen.add(key)
   assert np.isfinite(r['wall_ms']) and r['wall_ms']>0 and r['set_agreement'];outf=D/f'answers_{B}_{lo}_{label}_{rep}.npy';out=np.load(outf);old=np.load(OLD/f'answers_b{B}_{lo}_scan128_r0.npy');assert out.shape==(B,10) and np.array_equal(np.sort(out,axis=1),np.sort(old,axis=1))
   assert all(len(set(x))==10 for x in out)
   recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(out,gt[lo:lo+B])]))
   assert abs(recall-r['recall'])<1e-12
   routef=D/f'routes_{B}_{lo}_{label}.npy';route=np.load(routef);oldroute=np.load(OLD/f'routes_b{B}_{lo}.npy');assert route.shape==(B,256) and np.array_equal(route,oldroute);assert hashlib.sha256(route.tobytes()).hexdigest()==r['route_sha256'];routeschecked.add(routef.name)
   assert int(np.sum(sizes[route]))==r['useful_pairs']
   assert r['device_allocated_bytes']<32*1024**3
   if label.startswith('cut'):
    assert r['parts']==1 and r['nstreams']==1 and len(r['partitions'])==1
    p=r['partitions'][0];assert p['spec']==c[label];counts=np.bincount(route.ravel(),minlength=4096);bm,bn,wm,wn=p['shape'];tasks=int(np.sum(((counts+bm-1)//bm)*((sizes+bn-1)//bn)));assert tasks==p['logical_tile_count'] and tasks*bm*bn==r['tile_capacity_pairs'];assert p['query_axis']=='M' and p['K']==200
   report['outputs'].append(dict(file=outf.name,sha256=sha(outf),batch=B,lo=lo,label=label,repeat=rep,reference_set_equal=True,recall=recall));total+=B
  times=[r['wall_ms'] for r in rr];recalls=[r['recall'] for r in rr];mean=float(np.mean(times));summary=next(z for z in s['confirm'] if z['group']==[B,label]);assert summary['observations']==len(rr) and abs(summary['mean_ms']-mean)<1e-12 and abs(summary['recall_mean']-np.mean(recalls))<1e-12
  report['rows'].append(dict(batch=B,label=label,observations=len(rr),query_outputs=3*2048,mean_batch_wall_ms=mean,per_repeat_mean_ms=[float(np.mean([r['wall_ms'] for r in rr if r['repeat']==rep])) for rep in range(3)],recall=float(np.mean(recalls))))
assert total==61440 and len(seen)==270 and len(routeschecked)==90
report['archived_answer_files']=270;report['archived_query_outputs']=total;report['archived_route_files']=len(routeschecked)
for name,expected in s['source_sha256'].items():
 path=D/name
 report['sources'].append(dict(file=name,ledger_sha256=expected,local_available=path.exists(),local_sha256=sha(path) if path.exists() else None,matches_current_local=(sha(path)==expected) if path.exists() else None))
score=json.loads((D/'score_audit.json').read_text());assert len(score['rows'])==3 and all(r['score_count']==74367638 and r['max_abs']==0 and r['bad_count']==0 and r['nonfinite']==0 for r in score['rows']);report['reported_full_score_smoke']=dict(source_sha256=sha(D/'score_audit.json'),configurations=3,scores_each=74367638,max_abs=0,evidence='Recorded independent GPU score-check results; this CPU audit does not rerun the GPU score arrays.')
report['limitations']=['Outputs independently audited as top10 sets, not score-bitwise parity; exact routes retained for repeat0 and runtime comparison asserted for all repeats. Per-repeat route hash in confirm agrees with archived repeat0 route.', 'Complete configuration/range coverage plus CONFIRM_COMPLETE log/summary supports completion. confirm.json itself has no complete flag or run-time source ledger; summary source SHA is post-run provenance, not proof sources were immutable during confirmation. Current changed/unavailable source files are listed explicitly.', 'Tuning uses separate existing validation queries; original2048 confirmation cohort was historically observed. This is not pristine scientific holdout or a global-optimum claim.', 'Ordinary endpoints include GPU timing-event records, reported stage values are envelopes and cannot be treated as kernel-active sums. No new GPU work performed.', 'List/query partition pipeline and BIGANN main results are outside this confirmation checkpoint; source ownership/marker review is separate and their completed outputs remain to audit.']
(P/'AUDIT_T2I_CONFIRM.json').write_text(json.dumps(report,indent=2));lines=['# Independent T2I confirmation CPU audit','','PASS:270 answer arrays /61,440 query outputs and90 archived route arrays agree with original references. All10 method/B cohorts cover2048 queries×3 repeats. Frozen choices reproduce calibration median selection, all raw means match summary and sampled device usage stays below32GiB.','','| B | Method | Mean endpoint ms/batch |','|---:|---|---:|']
for r in report['rows']:lines.append(f'| {r["batch"]} | {r["label"]} | {r["mean_batch_wall_ms"]:.9f} |')
lines+=['','All methods retain recall@10=0.993798828125. Output checks are set equality under the established T2I contract.','']+['- '+v for v in report['limitations']]+[''];(P/'AUDIT_T2I_CONFIRM.md').write_text('\n'.join(lines));print(json.dumps(dict(passed=True,answer_files=270,query_outputs=total,route_files=len(routeschecked),source_mismatches=[r for r in report['sources'] if r['matches_current_local'] is False])))
