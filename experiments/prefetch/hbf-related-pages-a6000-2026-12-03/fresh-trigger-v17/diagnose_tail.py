"""Offline baseline-tail labels. Descriptive overlap, NOT counterfactual latency or online features."""
from pathlib import Path
import json,collections,re,math
p=Path(__file__).resolve().parent

def parse(f):
 req={};wave=collections.Counter();w=collections.defaultdict(lambda:{'pages':{},'pref':set()})
 for l in f.open():
  x=json.loads(l);s=x['slot'];ev=x['event'];i=x['id'];pg=x['page'];t=x['t_ps']
  if ev=='wave_known':wave[s]=pg;w[s,pg]['known']=t
  elif ev=='read_issue':
   req[i]={'page':pg,'slot':s,'required':bool(x['value']),'origin_pref':not x['value'],'wave':wave[s] if x['value'] else None,'issue':t}
   if x['value']:w[s,wave[s]]['pages'][pg]=req[i]
  elif ev=='frame_ready':req[i]['ready']=t
  elif ev=='promote':
   if i:
    r=req[i];r['required']=True;r['wave']=wave[s];w[s,wave[s]]['pages'][pg]=r;w[s,wave[s]]['pref'].add(pg)
  elif ev=='merge_start':w[s,wave[s]]['merge_start']=t
 return w
result=[]
for f in sorted(p.glob('full-*-ledger-*-m0.jsonl')):
 baseline=parse(f)
 for m in (6,7):
  other=f.with_name(f.name.replace('-m0.jsonl',f'-m{m}.jsonl'))
  if not other.exists():continue
  spec=parse(other)
  for key,base in baseline.items():
   if not base['pages']:continue
   v=spec[key];assert set(base['pages'])==set(v['pages'])
   ranked=sorted(base['pages'],key=lambda pg:base['pages'][pg]['ready']);tail=set(ranked[-max(1,math.ceil(len(ranked)*.1)):]);pref=v['pref'];last_time=base['pages'][ranked[-1]]['ready'];last_pages={pg for pg in ranked if base['pages'][pg]['ready']==last_time}
   result.append({'file':f.name,'mode':m,'slot':key[0],'wave':key[1],'demand':len(ranked),'pref_issued_hits':len(pref),'tail10_pages':len(tail),'tail10_hits':len(pref&tail),'last_ready_page_count':len(last_pages),'last_ready_prefetched':last_pages<=pref,'known_to_merge_baseline_us':(base['merge_start']-base['known'])/1e6,'known_to_merge_prefetch_us':(v['merge_start']-v['known'])/1e6})
(p/'tail-diagnosis.json').write_text(json.dumps({'waves':result,'limits':'first burst of each formal run only; baseline arrival-tail is retrospective label, not an online signal nor proof of causal criticality'},indent=2))
for m in (6,7):
 a=[x for x in result if x['mode']==m];print(m,'waves',len(a),'pref_hits',sum(x['pref_issued_hits'] for x in a),'tail10 hits/pages',sum(x['tail10_hits'] for x in a),sum(x['tail10_pages'] for x in a),'last-ready covered',sum(x['last_ready_prefetched'] for x in a))
