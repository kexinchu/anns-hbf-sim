from pathlib import Path
import json,collections
P=Path(__file__).resolve().parent;S=P.parent/'pressure-normal-first-v20'
def rows(p):
 for l in p.open():yield json.loads(l)
out=[]
for rep in (0,1):
 d=json.loads((P/f'analysis-b1-r{rep}.json').read_text());gs=[g for g in d['gates'] if g['views'] and g['union']['current']]
 waves=list(rows(S/f'full-b1-r{rep}-p0-waves.jsonl'))
 for q,m in sorted({(g['query'],g['mode']) for g in gs}):
  states={};active=set()
  for z in rows(S/f'full-b1-r{rep}-p0-ledger-b1-q{q}-m{m}.jsonl'):
   e,p,t=z['event'],z['page'],z['t_ps']
   if e=='score_done':states[t]=set(active)
   elif e=='fresh_propose':active.add(p)
   elif e in ('promote','cancel','discard'):active.discard(p)
   elif e=='query_done':active.clear()
  for g in gs:
   if g['query']!=q or g['mode']!=m:continue
   for w in waves:
    if w['query']!=q or w['mode']!=m or w['event']!='fresh_signal' or w['round']!=g['wave']-1:continue
    for target in set(g['release'])&set(w['pages']):
     free=64-len(states[w['t_ps']]);rank=sorted(w['pages']).index(target)+1;assert rank>free
     out.append(dict(rep=rep,query=q,mode=m,wave=g['wave'],page=target,signal_time=w['t_ps'],source=w['nd'],candidate_count=len(w['pages']),free=free,id_rank=rank))
(P/'REJECTIONS.json').write_text(json.dumps(out,indent=2));print('rejection exposures',len(out),'free slots',dict(collections.Counter(x['free'] for x in out)))
