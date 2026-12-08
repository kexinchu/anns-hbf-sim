"""Independent saved-artifact audit; no CUDA, no rerun of search, read-only inputs."""
from pathlib import Path
import json,hashlib,collections,sqlite3,math,gzip,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
GT=ROOT.parent/'shared/gt-v3/exact_l2_ids.npy'
gt=np.load(GT);gtsha=hashlib.sha256(GT.read_bytes()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sweep(intervals):
    events=[]
    for a,b in intervals:
        if b>a:events.extend(((a,1),(b,-1)))
    total=0;depth=0;last=0
    for t,d in sorted(events):
        if depth:total+=t-last
        depth+=d;last=t
    assert depth==0
    return total
def clip(a,b):return [(max(l,x),min(h,y)) for l,h in a for x,y in b if min(h,y)>max(l,x)]
out={'scope':'Independent local saved outputs/source/clock/profile audit; not actual HBF or pure-kernel throughput','errors':[],'cases':{},'isolation':{},'profiles':{}}
source_versions=collections.defaultdict(set);answers={}
for parent in ['formal-main-v1','profiles-v1']:
 for case in sorted((ROOT/parent).iterdir()):
  if not case.is_dir() or not (case/'config.json').exists():continue
  cfg=json.loads((case/'config.json').read_text());rows=json.loads((case/'rows.json').read_text());complete=json.loads((case/'complete.json').read_text())
  assert complete['complete'] and complete['windows']==len(rows)
  source=case/'loaded-source';checks=[]
  for f in source.iterdir():
   if not f.is_file():continue
   if f.name in cfg['source_sha256']:assert sha(f)==cfg['source_sha256'][f.name],f
   else:
    expected=[x['sha256'] for x in cfg['artifact_hashes'] if Path(x['path']).name==f.name]
    assert expected and sha(f)==expected[0],f
   source_versions[f.name].add(sha(f));checks.append(f.name)
  assert any(x['sha256']==gtsha for x in cfg['artifact_hashes'] if Path(x['path']).name=='exact_l2_ids.npy')
  assert len(rows)==cfg['repeats']*(cfg['count']//32)
  byrep=collections.defaultdict(list);cache_progress=[];recalls=[];clocks=[];budgets=[];time_counts=collections.Counter()
  for r in rows:
   rep,lo=r['repeat'],r['lo'];z=np.load(case/f'answers_r{rep}_q{lo}.npz');ids=z['ids'];dist=z['distances'];cand=z['candidates']
   assert ids.shape==(32,10) and dist.shape==ids.shape and cand.shape==(32,cfg['r'])
   assert np.all((ids>=0)&(ids<10_004_480)) and np.all((cand>=0)&(cand<10_004_480))
   assert np.isfinite(dist).all() and np.all(np.diff(dist,axis=1)>=0)
   assert all(len(set(row))==10 for row in ids)
   assert all(set(row).issubset(set(cc)) for row,cc in zip(ids,cand))
   recall=np.array([len(set(row)&set(target))/10 for row,target in zip(ids,gt[lo:lo+32])])
   assert np.array_equal(recall,z['recall']) and abs(float(recall.mean())-r['recall_mean'])<1e-12
   assert hashlib.sha256(ids.tobytes()).hexdigest()==r['answer_sha256']
   countstages=[s for s in r['stages'] if s.get('counted_in_phase_clock',True)]
   counted=sum(s['gpu_ms'] for s in countstages);assert abs(counted-r['gpu_event_envelopes_ms'])<1e-7
   gpu_ps=sum(int(s['gpu_ms']*1e9) for s in countstages)
   read_ps=sum(p['completed_ps']-p['submitted_ps'] for p in r['read_phases'])
   assert r['logical_completed_ps']-r['logical_start_ps']==r['logical_window_ps']
   assert r['logical_window_ps']==gpu_ps+read_ps,(case,lo,r['logical_window_ps'],gpu_ps+read_ps)
   for p in r['read_phases']:
    assert p['potential_address_known_ps']<=p['admission_decision_ready_ps']<=p['submitted_ps']<=p['completed_ps']
    assert p['delivery_bytes']<=64*1024**2
   if cfg['mode']=='FUNCTIONAL':
    assert sum(p['delivery_bytes'] for p in r['read_phases'])==r['model']['delivery_bytes']
    assert read_ps==0
   else:
    assert sum(p['delivery_bytes'] for p in r['read_phases'])==r['model_window_counters'].get('delivery_bytes',0)
    assert r['model']['config']['link_bytes_s']==3_000_000_000_000
    assert r['model']['config']['mode']==cfg['mode']
    assert not r['model']['performance_ready'] and not r['model']['hardware_calibrated']
   budget=r['memory']['logical_including_receiver_and_host_directory'];assert budget<=8*1024**3
   cache=r['payload_cache'];ledger=r['memory']['ledger']
   expected=r['memory']['pool_reserved']+(cache['lists']+cache['centroid_lists'])*32+ledger['host_directory_charged']+ledger['receiver_staging_reserve']
   assert expected==budget
   assert r['hbf_representation_bytes']<=r['hbf_storage_limit_bytes']
   byrep[rep].append(r);budgets.append(budget)
   recalls.extend(recall.tolist());clocks.append(dict(repeat=rep,lo=lo,gpu_event_ms=counted,read_completion_path_ms=read_ps/1e9,conditional_clock_ms=r['logical_window_ps']/1e9,harness_ms=r['harness_wall_ms']))
   for s in countstages:time_counts[s['name']]+=s['gpu_ms']
   answers[(case.name,rep,lo)]=(ids.copy(),cand.copy())
  for rep,rr in byrep.items():
   assert rr[0]['logical_start_ps']==0
   for prev,r in zip(rr,rr[1:]):
    assert prev['logical_completed_ps']==r['logical_start_ps']
    assert prev['payload_cache']['lists']<=r['payload_cache']['lists']
    assert prev['payload_cache']['centroid_lists']<=r['payload_cache']['centroid_lists']
   cache_progress.append(dict(rep=rep,lists=[r['payload_cache']['lists'] for r in rr],centroid_lists=[r['payload_cache']['centroid_lists'] for r in rr],cache_bytes=[r['payload_cache']['logical_bytes'] for r in rr],delivery_bytes=[r['model_window_counters'].get('delivery_bytes',0) for r in rr]))
  first_cache=[({k:v for k,v in rr[0]['payload_cache'].items() if k!='full_working_set_ps'},rr[0]['model_window_counters'].get('delivery_bytes',0)) for rr in byrep.values()]
  assert all(x==first_cache[0] for x in first_cache),case
  mean=float(np.mean(recalls));assert abs(mean-complete['mean_recall'])<1e-12
  warm=json.loads((case/'warmup.json').read_text());assert warm['queries']=='0:32 tune only' and warm['metrics']['model']['scope']=='FUNCTIONAL ONLY; no HBF simulation'
  unique_recalls=np.array(recalls[:cfg['count']]);se=float(unique_recalls.std(ddof=1)/np.sqrt(len(unique_recalls)))
  out['cases'][parent+'/'+case.name]=dict(unique_queries=cfg['count'],repetitions=cfg['repeats'],recall=mean,recall_SE_unique_queries=se,nominal_normal_lower95=mean-1.96*se,source_files_verified=checks,maximum_logical_budget_bytes=max(budgets),cache_progress=cache_progress,windows=clocks,counted_stage_event_ms=dict(time_counts),clock_identity_exact=True,quality_and_ids_valid=True)
for kind in ['A','B','C','C-fixed']:
 for rep in range(3 if kind!='C-fixed' else 1):
  for lo in range(4608,4736,32):
   key=(kind+'-L3',rep,lo);key2=(kind+'-P3',rep,lo)
   assert all(np.array_equal(x,y) for x,y in zip(answers[key],answers[key2])),(key,key2)
out['source_versions']={k:sorted(v) for k,v in source_versions.items()}
for name in ['isolation-main-v1','isolation-profile-v1']:
 d=ROOT/name;samples=[json.loads(x) for x in (d/'gpu_samples.jsonl').read_text().splitlines()];comp=json.loads((d/'completion.json').read_text());assert comp['returncode']==0
 counts=[len([x for x in s.get('apps','').splitlines() if x.strip()]) for s in samples];assert max(counts)<=1
 out['isolation'][name]=dict(samples=len(samples),max_sampled_compute_contexts=max(counts),scope='Finite samples only; no proof against intersample jobs')
for kind in 'ABC':
 path=ROOT/'profiles-v1'/f'{kind}-profile.sqlite';db=sqlite3.connect('file:'+str(path.resolve())+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
 strings=dict(db.execute('select id,value from StringIds'));nv=[dict(r) for r in db.execute('select * from NVTX_EVENTS where end is not null')]
 kernels=[dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL')];assert len({r['globalPid'] for r in kernels})==1
 labels=collections.defaultdict(list)
 for r in nv:labels[r['text'] or strings.get(r['textId'],'')].append((r['start'],r['end']))
 # Select explicit measured stage names, not ANN_WINDOW or nested LUT/ADC/TOPR.
 profcase=out['cases']['profiles-v1/'+kind+'-endpoint'];pr=json.loads((ROOT/'profiles-v1'/f'{kind}-endpoint/rows.json').read_text())[0]
 counted_names={s['name'] for s in pr['stages'] if s.get('counted_in_phase_clock',True)}
 ranges=[pair for name in counted_names for pair in labels[name]]
 kp=[(r['start'],r['end']) for r in kernels];gp=list(kp)
 for table in ['CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
  gp.extend((r[0],r[1]) for r in db.execute('select start,end from '+table))
 runtime=[dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')]
 corr={r['correlationId'] for r in runtime if any(lo<=r['start'] and r['end']<=hi for lo,hi in ranges)}
 attributed=[(r['start'],r['end']) for r in kernels if r['correlationId'] in corr]
 missing=[r['correlationId'] for r in kernels if r['correlationId'] not in {a['correlationId'] for a in runtime}]
 formal=out['cases']['formal-main-v1/'+kind+'-P3']['windows'][0]
 pairs=answers[(kind+'-endpoint',0,4608)];baseline=answers[(kind+'-P3',0,4608)]
 out['profiles'][kind]=dict(capture_sha256=sha(path),selected_counted_stage_names=sorted(counted_names),compute_NVTX_union_ns=sweep(ranges),kernel_time_overlap_with_NVTX_ns=sweep(clip(kp,ranges)),capture_full_kernel_union_ns=sweep(kp),kernel_union_attributed_by_launch_correlation_ns=sweep(attributed),kernels_without_runtime_correlation=missing,recorded_activity_union_in_compute_ns=sweep(clip(gp,ranges)),GPU_event_ms_profile=pr['gpu_event_envelopes_ms'],GPU_event_ms_formal_first_window=formal['gpu_event_ms'],profile_formal_candidate_arrays_equal=np.array_equal(pairs[1],baseline[1]),profile_formal_answer_arrays_equal=np.array_equal(pairs[0],baseline[0]),scope='Profiler-disturbed diagnostic. Stage NVTX pops before event sync; overlap truncates asynchronous tails. Attribute full kernels by runtime launch correlation, not NVTX intersection; no CPU-gap claim.')
out['pass']=True
(ROOT/'REVIEW.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))
