#!/usr/bin/env python3
"""Finish host-only tuning, freeze choices, then run interleaved confirmation."""
import json,statistics,collections,subprocess,random,time,hashlib
from pathlib import Path
r=Path('/home/kec23008/bc-native-closedloop-20261123');o=r/'host-ablation-v1'
def read(p):return json.loads(p.read_text())
def wait(d):
 while not (d/'complete.json').exists():time.sleep(5)
 return read(d/'rows.json')
def run(matrix,name):
 f=o/(name+'.json');assert not f.exists();f.write_text(json.dumps(matrix,indent=2)+'\n')
 with (o/(name+'-driver.log')).open('w') as log:
  subprocess.run(['python3',str(o/'run_campaign.py'),'--matrix',str(f),'--out',str(o/name)],stdout=log,stderr=subprocess.STDOUT,check=True)
 return wait(o/name)
def groups(rows):
 g=collections.defaultdict(list)
 for row in rows:g[tuple(row['config']['args'])].append(row)
 good=[]
 for args,rs in g.items():
  if len(rs)!=3 or not all(x['returncode']==0 and x['run']['measured_budget_pass'] and x['summary']['recall_at_10']>=.9925 for x in rs):continue
  c=dict(rs[0]['config']);c['args']=list(args);c['name']=c['name'].split('-',1)[1];c.pop('block',None)
  c['tune_qps_median']=statistics.median(x['summary']['qps'] for x in rs)
  c['tune_recall_min']=min(x['summary']['recall_at_10'] for x in rs)
  good.append(c)
 return sorted(good,key=lambda c:c['tune_qps_median'],reverse=True)
def best(candidates,pred):
 matches=[c for c in candidates if pred(c)]
 assert matches,'No qualified candidate for declared branch'
 return matches[0]
def change(args,key,value):
 args=list(args);i=args.index(key);args[i+1]=str(value);return args

page=groups(wait(o/'page-tune'));pipe0=groups(wait(o/'pipe-tune-v2'))
ref_rows=wait(o/'pipe-refine')
seed=sorted(pipe0+groups(ref_rows),key=lambda c:c['tune_qps_median'],reverse=True)
concur=[]
for cache in [False,True]:
 for early in [0,2]:
  c=best(seed,lambda c:bool(c['pages'])==cache and c['early']==early)
  for threads in [16,32]:
   args=change(change(c['args'],'--width',8),'--threads',threads)
   concur.append(dict(c,args=args,name=c['name']+f'-concurrency{threads}',width=8,threads=threads))
rng=random.Random(39101);matrix=[]
for block in range(1,4):
 order=concur.copy();rng.shuffle(order)
 matrix.extend(dict(c,name=f'b{block}-'+c['name'],block=block) for c in order)
concur_rows=run(matrix,'pipe-concurrency')
pipe=sorted(seed+groups(concur_rows),key=lambda c:c['tune_qps_median'],reverse=True)
selected=[]
for family in ['starling','octopus']:
 for joint in [False,True]:
  c=best(page,lambda c:c['family']==family and bool(c['nodes'])==joint)
  selected.append(dict(c,label=family+('-joint' if joint else '-page')))
for cache in [False,True]:
 for early in [0,2]:
  c=best(pipe,lambda c:bool(c['pages'])==cache and c['early']==early)
  selected.append(dict(c,label=f'pipe-{"cache" if cache else "nocache"}-{"ooo" if early else "fifo"}'))
champ=best(pipe,lambda c:c['pages']>0 and c['early']==2)
for cache in [False,True]:
 for early in [0,2]:
  args=change(change(champ['args'],'--cache-pages',champ['pages'] if cache else 0),'--early-promote',early)
  selected.append(dict(champ,args=args,pages=champ['pages'] if cache else 0,early=early,label=f'matched-{"cache" if cache else "nocache"}-{"ooo" if early else "fifo"}'))
# Retain all selected labels, but execute identical argument configurations once per block.
for c in selected:c['args']=change(c['args'],'--split','test')
old=read(r/'final-v1-test.json')['cases']
for key,label in [('0067ea60cb501a8a','original-pipe'),('c126ca4f99262c8b','original-starling'),('2bc456b42c8fa073','original-octopus'),('cc62ad0d7e2826c4','original-aisaq')]:
 c=next(c for c in old if c['id']=='test-b1-'+key)
 selected.append(dict(label=label,family=c['family'],args=[str(r/c['adapter']),'--root',str(r),'--split','test','--budget-mib','512',*c['args']]))
# Exact new-build no-cache counterpart of the frozen original Pipe configuration.
oldpipe=next(c for c in selected if c['label']=='original-pipe')
newargs=oldpipe['args'].copy();newargs[0]=str(r/'run_pipe_host_v2.py');newargs+=['--cache-pages','0','--early-promote','0']
selected.append(dict(label='new-build-original-pipe-config',family='pipe',args=newargs))
unique={}
for c in selected:
 key=tuple(c['args'])
 if key not in unique:unique[key]=dict(c,labels=[],name='cfg-'+hashlib.sha256(json.dumps(c['args']).encode()).hexdigest()[:12])
 unique[key]['labels'].append(c['label'])
choices=list(unique.values())
manifest=dict(scope='Only tune256 selected parameters; previously exposed test1024 is confirmation.',choices=choices,matched_champion=champ,tune_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [o/'page-tune/rows.json',o/'pipe-tune-v2/rows.json',o/'pipe-refine/rows.json',o/'pipe-concurrency/rows.json']})
assert not (o/'selection.json').exists();(o/'selection.json').write_text(json.dumps(manifest,indent=2)+'\n')
anchor=next(c for c in old if c['id']=='test-b1-anchor-pre')
anchorargs=[str(r/anchor['adapter']),'--root',str(r),'--split','test','--budget-mib','512',*anchor['args']]
matrix=[];rng=random.Random(171123)
for block in range(1,6):
 matrix.append(dict(name=f'b{block}-anchor-pre',args=anchorargs,block=block,labels=['anchor-pre']))
 order=choices.copy();rng.shuffle(order)
 matrix.extend(dict(c,name=f'b{block}-'+c['name'],block=block) for c in order)
 matrix.append(dict(name=f'b{block}-anchor-post',args=anchorargs,block=block,labels=['anchor-post']))
run(matrix,'confirmation')
profiles=[]
for c in choices:
 if any(label.startswith('matched-') for label in c['labels']) or 'new-build-original-pipe-config' in c['labels']:
  args=change(change(c['args'],'--split','profile'),'--kind','instrumented');args+=['--trace-limit','32']
  for rep in range(1,4):profiles.append(dict(c,name=f'r{rep}-'+c['name'],args=args,rep=rep))
run(profiles,'profiles')
(o/'execution-complete.json').write_text(json.dumps(dict(complete=True,confirmation_cases=len(matrix),profile_cases=len(profiles))))
print('Native execution complete; independent output and timeline audits remain.',flush=True)
