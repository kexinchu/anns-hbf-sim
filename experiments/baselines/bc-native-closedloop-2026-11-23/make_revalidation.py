#!/usr/bin/env python3
"""Select on tune only and repeat finalists in a shared measurement epoch."""
import argparse,hashlib,json,random
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--rows',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--per-cell',type=int,default=2);a=ap.parse_args()
root=Path(__file__).resolve().parent;allrows=json.loads(a.rows.read_text())['rows']
phases=['tuning-pipe-refine-v1','tuning-pipe-near-target-v1','tuning-pipe-nav50-v1','tuning-pipe-quality-bracket-v1','tuning-aisaq-cacheplus-compact-v2','tuning-aisaq-full-auto-guarded-v3','tuning-aisaq-branch-coverage-v1','tuning-page-frozen-distinct-v2','tuning-page-node240-v1','tuning-pagecache-grid-v1','tuning-final-refine-v1']
rows=[r for r in allrows if r['phase'] in phases and r.get('summary') and r['exit_code']==0 and 'validation_error' not in r]
def normalize(c):
 c=json.loads(json.dumps(c));c.pop('budget_mib',None)
 if c['family']=='aisaq':c['adapter']='aisaq/run_case_cacheplus_v3.py'
 return c
def key(c):return hashlib.sha256(json.dumps([c['family'],c['adapter'],c['args']],separators=(',',':')).encode()).hexdigest()[:16]
selected={};cells=[];missing=[]
for family in ['aisaq','starling','octopus','pipeann']:
 for T in [1,8]:
  for B in [256,512]:
   for target,margin in [(.95,.005),(.99,.0025)]:
    eligible=[r for r in rows if r['family']==family and r['case']['features']['threads']==T and r['peak_rss_kib']<=B*1024 and r['summary']['recall_at_10']+1e-12>=target+margin]
    eligible.sort(key=lambda r:-r['summary']['qps']);kept=[]
    for r in eligible:
     c=normalize(r['case']);k=key(c)
     if k in kept:continue
     kept.append(k)
     if k not in selected:selected[k]=dict(case=c,source_phase=r['phase'],source_id=r['id'],source_qps=r['summary']['qps'],source_recall=r['summary']['recall_at_10'])
     if len(kept)>=a.per_cell:break
    # Preserve each compatible mechanism branch across device epochs.
    # Older QPS never eliminates a whole later-tested branch.
    branch_seen=set()
    for r in eligible:
     c=normalize(r['case']);f=c['features']
     if family=='aisaq':branch=(f.get('method'),f.get('cache_policy','bfs'))
     elif family in ['starling','octopus']:
      branch=('page' if f.get('page_cache_pages',0)>0 else ('node' if f.get('cache_nodes',0)>0 else 'uncached'),f.get('nav'))
     else:branch=(f.get('codec'),f.get('mode'))
     if branch in branch_seen:continue
     branch_seen.add(branch);k=key(c)
     if k not in kept:kept.append(k)
     if k not in selected:selected[k]=dict(case=c,source_phase=r['phase'],source_id=r['id'],source_qps=r['summary']['qps'],source_recall=r['summary']['recall_at_10'])
    # Add a predeclared higher-quality backup, chosen only on tuning.
    backup_threshold=target+margin+(.005 if target==.95 else .0025)
    backup=next((r for r in eligible if r['summary']['recall_at_10']>=backup_threshold),None)
    if backup is not None:
     c=normalize(backup['case']);k=key(c)
     if k not in kept:kept.append(k)
     if k not in selected:selected[k]=dict(case=c,source_phase=backup['phase'],source_id=backup['id'],source_qps=backup['summary']['qps'],source_recall=backup['summary']['recall_at_10'])
    cell=dict(family=family,threads=T,budget_mib=B,target=target,tuning_admission=target+margin,candidates=kept);cells.append(cell)
    if not kept:missing.append(cell)
assert not missing,('Missing qualified tuning cells',missing)
ordered=sorted(selected);cases=[]
anchor=next(c for c in json.loads((root/'initial_matrix_v1.json').read_text())['cases'] if c['id']=='starling-nav10-L40')
for block in [1,2,3]:
 order=ordered[:];random.Random(20261210+block).shuffle(order)
 for phase in ['pre',*order,'post']:
  if phase in ['pre','post']:
   c=json.loads(json.dumps(anchor));c['id']=f'reval-b{block}-anchor-{phase}';c['family']='anchor';c['features'].update(anchor=True,block=block)
  else:
   c=json.loads(json.dumps(selected[phase]['case']));c['id']=f'reval-b{block}-{phase}';c['features'].update(candidate_key=phase,block=block,source_phase=selected[phase]['source_phase'],source_id=selected[phase]['source_id'])
  cases.append(c)
spec=dict(phase='common_epoch_finalist_revalidation_v1',split='tune',shuffle_seed=None,cases=cases,selection_input_sha256=hashlib.sha256(a.rows.read_bytes()).hexdigest(),candidate_definitions=selected,cells=cells,scope='All configurations selected only on tune. Three fresh interleaved blocks; early/late screening QPS are NOT pooled into final ranking. Anchor pre/post each block; no mathematical anchor normalization.')
a.out.write_text(json.dumps(spec,indent=2)+'\n');print(json.dumps(dict(candidates=len(selected),cases=len(cases),cells=len(cells))))
