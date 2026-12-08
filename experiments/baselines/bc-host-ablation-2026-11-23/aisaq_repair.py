#!/usr/bin/env python3
import json,subprocess,time,random
from pathlib import Path
r=Path('/home/kec23008/bc-native-closedloop-20261123');o=r/'host-ablation-v1'
while not (o/'fill-execution-complete.json').exists():time.sleep(5)
sel=json.loads((o/'selection.json').read_text())['choices'];fill=json.loads((o/'fill-selection.json').read_text())['choices']
aisaq=next(c for c in sel if 'original-aisaq' in c['labels'])['args']+['--cpus','32-39']
configs=[dict(name='aisaq-corrected',labels=['aisaq-corrected'],args=aisaq),dict(name='v2-strong-host',labels=['v2-strong-host'],args=next(c for c in sel if 'pipe-cache-ooo' in c['labels'])['args']),dict(name='fill-best',labels=['fill-best'],args=next(c for c in fill if 'fill-best' in c['labels'])['args'])]
old=json.loads((r/'final-v1-test.json').read_text())['cases'];an=next(c for c in old if c['id']=='test-b1-anchor-pre')
anchor=[str(r/an['adapter']),'--root',str(r),'--split','test','--budget-mib','512',*an['args']]
cases=[];rng=random.Random(48721)
for b in range(1,6):
 cases.append(dict(name=f'b{b}-anchor-pre',labels=['anchor-pre'],block=b,args=anchor))
 order=configs.copy();rng.shuffle(order)
 cases.extend(dict(c,name=f'b{b}-'+c['name'],block=b) for c in order)
 cases.append(dict(name=f'b{b}-anchor-post',labels=['anchor-post'],block=b,args=anchor))
p=o/'aisaq-repair.json';assert not p.exists();p.write_text(json.dumps(cases,indent=2))
with (o/'aisaq-repair-driver.log').open('w') as f:subprocess.run(['python3',str(o/'run_campaign.py'),'--matrix',str(p),'--out',str(o/'aisaq-repair')],stdout=f,stderr=subprocess.STDOUT,check=True)
print('Fresh paired AiSAQ comparison finished; preserve earlier launch failures.',flush=True)
