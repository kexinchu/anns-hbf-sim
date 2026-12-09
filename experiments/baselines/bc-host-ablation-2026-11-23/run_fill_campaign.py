#!/usr/bin/env python3
import json,random,statistics,collections,subprocess,time,hashlib
from pathlib import Path
r=Path('/home/kec23008/bc-native-closedloop-20261123');o=r/'host-ablation-v1'
def read(p):return json.loads(p.read_text())
def change(args,k,v):
 aa=list(args);aa[aa.index(k)+1]=str(v);return aa
def run(cases,name):
 p=o/(name+'.json');assert not p.exists();p.write_text(json.dumps(cases,indent=2))
 with (o/(name+'-driver.log')).open('w') as f:
  subprocess.run(['python3',str(o/'run_campaign.py'),'--matrix',str(p),'--out',str(o/name)],stdout=f,stderr=subprocess.STDOUT,check=True)
 return read(o/name/'rows.json')
while not (o/'execution-complete.json').exists():time.sleep(5)
old=read(o/'selection.json')['choices'];champ=next(c for c in old if 'pipe-cache-ooo' in c['labels'])
base=[str(r/'run_pipe_host_v3.py'),'--split','tune','--kind','timing','--threads','8','--width','8','--L','60','--mem-L','10','--budget-mib','512','--nbr-type','rabitq8','--sqpoll','off','--index','/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/rabitq8-nav10/index','--cache-pages','48000','--cache-rank',str(o/'pipe-nav10-rank.bin'),'--early-promote','2','--fill-window','1']
configs=[dict(name=f'fill-L{L}-W{W}',args=change(change(base,'--L',L),'--width',W),L=L,width=W) for L in [50,60,70] for W in [4,8,16]]
configs.append(dict(name='v3-fill-off-control',args=change(base,'--fill-window',0),L=60,width=8))
rng=random.Random(6823);cases=[]
for block in range(1,4):
 order=configs.copy();rng.shuffle(order)
 cases.extend(dict(c,name=f'b{block}-'+c['name'],block=block) for c in order)
rows=run(cases,'fill-tune');groups=collections.defaultdict(list)
for x in rows:groups[tuple(x['config']['args'])].append(x)
qualified=[]
for args,rr in groups.items():
 if args[args.index('--fill-window')+1]!='1':continue
 if len(rr)==3 and all(x['returncode']==0 and x['run']['measured_budget_pass'] and x['summary']['recall_at_10']>=.9925 for x in rr):
  qualified.append(dict(args=list(args),tune_qps=statistics.median(x['summary']['qps'] for x in rr)))
assert qualified,'No fill-window configuration qualified; inspect outputs without test-based retuning.'
best=max(qualified,key=lambda c:c['tune_qps']);testargs=change(best['args'],'--split','test')
choices=[dict(label='fill-best',args=testargs),dict(label='fill-matched-off',args=change(testargs,'--fill-window',0)),dict(label='v3-fill-off-original-config',args=change(change(base,'--split','test'),'--fill-window',0)),dict(label='v2-strong-host',args=champ['args']),dict(label='original-pipe',args=next(c for c in old if 'original-pipe' in c['labels'])['args'])]
unique={}
for c in choices:
 key=tuple(c['args'])
 if key not in unique:unique[key]=dict(args=c['args'],labels=[],name='cfg-'+hashlib.sha256(json.dumps(c['args']).encode()).hexdigest()[:12])
 unique[key]['labels'].append(c['label'])
choices=list(unique.values());(o/'fill-selection.json').write_text(json.dumps(dict(choices=choices,best=best,tune_sha256=hashlib.sha256((o/'fill-tune/rows.json').read_bytes()).hexdigest()),indent=2))
oldmatrix=read(r/'final-v1-test.json')['cases'];an=next(c for c in oldmatrix if c['id']=='test-b1-anchor-pre')
anchor=[str(r/an['adapter']),'--root',str(r),'--split','test','--budget-mib','512',*an['args']]
cases=[];rng=random.Random(778111)
for block in range(1,6):
 cases.append(dict(name=f'b{block}-anchor-pre',args=anchor,block=block,labels=['anchor-pre']))
 order=choices.copy();rng.shuffle(order)
 cases.extend(dict(c,name=f'b{block}-'+c['name'],block=block) for c in order)
 cases.append(dict(name=f'b{block}-anchor-post',args=anchor,block=block,labels=['anchor-post']))
run(cases,'fill-confirmation')
profiles=[]
for c in choices:
 if 'fill-best' in c['labels'] or 'fill-matched-off' in c['labels']:
  args=change(change(c['args'],'--split','profile'),'--kind','instrumented')+['--trace-limit','32']
  for rep in range(1,4):profiles.append(dict(c,args=args,name=f'r{rep}-'+c['name'],rep=rep))
run(profiles,'fill-profiles')
(o/'fill-execution-complete.json').write_text(json.dumps(dict(complete=True,confirmation=len(cases),profiles=len(profiles))))
print('Fill-window native experiment completed.',flush=True)
