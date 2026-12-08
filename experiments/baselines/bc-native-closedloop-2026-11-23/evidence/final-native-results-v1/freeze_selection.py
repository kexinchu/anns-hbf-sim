#!/usr/bin/env python3
"""Freeze quality/resource selection and executable assets before any test."""
import argparse,fcntl,hashlib,json,math,random,statistics,time
from pathlib import Path
from runtime_fingerprints import collect_assets,fingerprint_assets,verify_case
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--revalidation',type=Path,required=True);p.add_argument('--output-prefix',type=Path,required=True);a=p.parse_args();a.root=a.root.resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clone(x):return json.loads(json.dumps(x))
def good(r):return r['exit_code']==0 and r.get('summary') and 'validation_error' not in r and math.isfinite(r['summary']['qps']) and r['summary']['qps']>0
old_manifest=json.loads((a.revalidation/'manifest.json').read_text());spec=old_manifest['spec'];assert sha(a.root/'run_matrix_v2.py')==old_manifest['script_sha256'];rows=[json.loads(x) for x in (a.revalidation/'rows.jsonl').read_text().splitlines()]
assert (a.revalidation/'complete.json').exists();definitions=spec['candidate_definitions'];stats={}
for key,definition in definitions.items():
 rs=[r for r in rows if r['case']['features'].get('candidate_key')==key]
 if len(rs)!=3 or not all(good(r) for r in rs):continue
 assert {r['case']['features']['block'] for r in rs}=={1,2,3} and len({r['id'] for r in rs})==3
 assert len({r['adapter_sha256'] for r in rs})==1 and len({r['fingerprint_key'] for r in rs})==1
 configs=[]
 for r in rs:
  folder=a.revalidation/r['id'];cfg=json.loads(next(folder/x for x in ['config.json','configuration.json','case.json'] if (folder/x).exists()).read_text());configs.append(cfg)
 assert len({x['binary_sha256'] for x in configs})==1
 stats[key]=dict(fingerprint_key=rs[0]['fingerprint_key'],qps_samples=[r['summary']['qps'] for r in rs],qps_median=statistics.median(r['summary']['qps'] for r in rs),recall_min=min(r['summary']['recall_at_10'] for r in rs),recall_max=max(r['summary']['recall_at_10'] for r in rs),peak_rss_kib_max=max(r['peak_rss_kib'] for r in rs),binary_sha256=configs[0]['binary_sha256'],adapter_sha256=rs[0]['adapter_sha256'],revalidation_ids=[r['id'] for r in rs])
cells=[];selected={};missing=[]
for cell0 in spec['cells']:
 cell=clone(cell0);eligible=[k for k in cell['candidates'] if k in stats and stats[k]['recall_min']+1e-12>=cell['tuning_admission'] and stats[k]['peak_rss_kib_max']<=cell['budget_mib']*1024];eligible.sort(key=lambda k:-stats[k]['qps_median'])
 if not eligible:missing.append(cell);continue
 key=eligible[0];cell.update(selected_key=key,ranking=eligible);cells.append(cell)
 if key not in selected:selected[key]=dict(definitions[key],revalidation=stats[key],cells=[])
 selected[key]['cells'].append({k:cell[k] for k in ['family','threads','budget_mib','target']})
assert not missing,('No eligible tuning finalist; resolve on tune before test',missing)
paired_ablations=[]
for key,v in list(selected.items()):
 v['measurement_budget_mib']=min(c['budget_mib'] for c in v['cells']);c0=v['case'];f=c0['features']
 if c0['family'] in ['starling','octopus'] and f.get('page_cache_pages',0)>0 and any(c['threads']==8 and c['target']==.99 for c in v['cells']):
  c=clone(c0);c['args'][c['args'].index('--page-cache-pages')+1]='0';c['features']['page_cache_pages']=0;aux='off-'+hashlib.sha256(json.dumps([c['adapter'],c['args']]).encode()).hexdigest()[:12]
  if aux not in selected:selected[aux]=dict(case=c,cells=[],control_for=[],inherited_requirements=[],measurement_budget_mib=v['measurement_budget_mib'],revalidation=None,source_phase='predeclared_cache_off_control',source_id=key)
  selected[aux]['control_for'].append(key);selected[aux]['inherited_requirements']+=clone(v['cells']);paired_ablations.append(dict(cached_key=key,control_key=aux,scope='Same settings except ordinary static page cache disabled; full returned IDs/distances must be compared'))
anchors=[r for r in rows if r['family']=='anchor'];assert len(anchors)==6 and all(good(r) for r in anchors);assert len({r['adapter_sha256'] for r in anchors})==1
anchor_binary_hashes=[];anchor_stats=[]
for r in anchors:anchor_binary_hashes.append(json.loads((a.revalidation/r['id']/'case.json').read_text())['binary_sha256'])
assert len(set(anchor_binary_hashes))==1
for block in [1,2,3]:
 rs=[r for r in anchors if r['case']['features']['block']==block];assert len(rs)==2
 pre=next(r for r in rs if r['id'].endswith('-pre'));post=next(r for r in rs if r['id'].endswith('-post'));q1=pre['summary']['qps'];q2=post['summary']['qps'];ratio=q2/q1;anchor_stats.append(dict(block=block,pre_qps=q1,post_qps=q2,ratio=ratio,nonstationary=max(ratio,1/ratio)>1.15))
anchor=clone(anchors[0]['case']);testcases=[]
for block in range(1,6):
 order=sorted(selected);random.Random(20261220+block).shuffle(order)
 for k in ['pre',*order,'post']:
  if k in ['pre','post']:
   c=clone(anchor);c['id']=f'test-b{block}-anchor-{k}';c['features'].update(block=block);c['budget_mib']=256;c['fingerprint_key']='test:anchor:timing'
  else:
   c=clone(selected[k]['case']);c['id']=f'test-b{block}-{k}';c['features'].update(selected_key=k,block=block);c['budget_mib']=selected[k]['measurement_budget_mib'];c['fingerprint_key']='test:'+k+':timing'
  testcases.append(c)
profiles=[];counters=[]
for k,v in sorted(selected.items()):
 c=clone(v['case']);c['features']['selected_key']=k;c['budget_mib']=v['measurement_budget_mib'];c['args'][c['args'].index('--kind')+1]='instrumented'
 if c['family'] in ['aisaq','pipeann']:
  z=clone(c);z['id']='counter-'+k;z['fingerprint_key']='test:'+k+':instrumented';counters.append(z)
 c['id']='profile-'+k;c['fingerprint_key']='profile:'+k+':instrumented'
 if c['family']=='aisaq':c['args']+=['--trace-stages']
 if c['family']=='pipeann':c['args']+=['--trace-limit','32']
 profiles.append(c)
assets={};cache={}
with (a.root/'measurement.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for v in selected.values():
  if v.get('revalidation'):verify_case(a.root,v['case'],'tune',old_manifest['runtime_fingerprints'][v['revalidation']['fingerprint_key']],full_sha=True,sha_cache=cache)
 verify_case(a.root,anchor,'tune',old_manifest['runtime_fingerprints'][anchors[0]['fingerprint_key']],full_sha=True,sha_cache=cache)
 for split,cs in [('test',testcases),('test',counters),('profile',profiles)]:
  for c in cs:
   fk=c['fingerprint_key']
   if fk in assets:continue
   assets[fk]=fingerprint_assets(collect_assets(a.root,c,split),cache)
   if split=='test' and c['args'][c['args'].index('--kind')+1]=='timing':
    k=c['features'].get('selected_key');v=selected.get(k)
    if v and v.get('revalidation'):
     assert sha(a.root/c['adapter'])==v['revalidation']['adapter_sha256']
     assert next(x['sha256'] for x in assets[fk]['files'] if x['path']==assets[fk]['case_binding']['binary'])==v['revalidation']['binary_sha256']
 data_hashes={str(p.relative_to(a.root)):sha(p) for pat in ['*.fbin','*.truth','*_qids.npy'] for p in sorted((a.root/'data').glob(pat))}
manifest=dict(created_ns=time.time_ns(),data_sha256=data_hashes,freezer_sha256=sha(__file__),runner_sha256=sha(a.root/'run_matrix_v2.py'),revalidation_manifest_sha256=sha(a.revalidation/'manifest.json'),revalidation_rows_sha256=sha(a.revalidation/'rows.jsonl'),cells=cells,selected=selected,paired_ablations=paired_ablations,all_candidate_statistics=stats,anchor_stats=anchor_stats,revalidation_nonstationary=any(x['nonstationary'] for x in anchor_stats),runtime_fingerprints=assets,scope='Selection uses only three fresh tune blocks; older screening timings are not pooled. No test result consulted. Common recall thresholds, actual heldout quality reported.',memory='Native high-water RSS, observed not cgroup-enforced; separately frozen cache building is construction.')
selection=a.output_prefix.with_name(a.output_prefix.name+'-selection.json');assert not selection.exists();selection.write_text(json.dumps(manifest,indent=2)+'\n');h=sha(selection)
for suffix,split,cs in [('-test','test',testcases),('-counters','test',counters),('-profiles','profile',profiles)]:
 path=a.output_prefix.with_name(a.output_prefix.name+suffix+'.json');assert not path.exists();path.write_text(json.dumps(dict(phase=suffix,split=split,shuffle_seed=None,selection_manifest_file=str(selection.resolve()),selection_manifest_sha256=h,cases=cs),indent=2)+'\n')
print(json.dumps(dict(selected_including_controls=len(selected),cells=len(cells),test_cases=len(testcases),counter_cases=len(counters),profile_cases=len(profiles),selection_sha256=h,anchor_stats=anchor_stats)))
