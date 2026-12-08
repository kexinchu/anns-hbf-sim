from pathlib import Path
import json,collections
P=Path(__file__).resolve().parent;SRC=P.parent/'fused-notify-v18'
def load(B,r,m):return json.loads((P/f'trace-b{B}-r{r}-m{m}.json').read_text())
results=[];examples=[]
for B in (1,8):
 for m in (8,10):
  aa=[load(B,r,m) for r in (0,1)];js=[j for a in aa for j in a['jobs']];ws=[w for a in aa for w in a['waves']]
  d=dict(B=B,mode=m,queries=2*B,ready_hit_pages=sum(len(j['ready_hit_pages']) for j in js),support_pages=sum(len(j['ready_hit_pages']) for j in js if j['ready_hit_threshold_support']),pressure_only_pages=sum(len(j['ready_hit_pages']) for j in js if not j['normal_threshold']),surplus_pages=sum(len(j['ready_hit_pages']) for j in js if j['normal_threshold'] and not j['ready_hit_threshold_support']),support_jobs=sum(j['ready_hit_threshold_support'] for j in js),support_immediate=sum(j['ready_hit_threshold_support'] and j['eligible_lag_ps']==1 for j in js),waves=len(ws),tail_pref_waves=sum(w['last_ready_is_pref'] for w in ws))
  assert d['ready_hit_pages']==d['support_pages']+d['pressure_only_pages']+d['surplus_pages']
  d['baseline_tail_covered_by_proposal_waves']=0;d['baseline_tail_waves']=0
  for r,a in enumerate(aa):
   proposed=collections.defaultdict(set)
   for line in (SRC/f'full-b{B}-r{r}-waves.jsonl').open():
    z=json.loads(line)
    if z['mode']==m and z['event']=='fresh_signal' and 144<=z['query']<144+B:proposed[z['query']-144,z['round']].update(z['pages'])
   base=load(B,r,0)
   for w in base['waves']:
    if w['wave']==1:continue
    d['baseline_tail_waves']+=1
    d['baseline_tail_covered_by_proposal_waves']+=bool(set(w['last_ready_pages'])&proposed[w['slot'],w['wave']-1])
   for j in a['jobs']:
    if j['short_nonterminal']:
     peers=[x for x in a['jobs'] if x['start']==j['start'] and x['normal_threshold']]
     examples.append(dict(B=B,rep=r,mode=m,query=j['slot']+144,wave=j['wave'],time_us=j['start']/1e6,pages=len(j['pages']),remaining=j['remaining'],pref_frames=j['pref_frames'],normal_peer_jobs=len(peers),normal_peer_pages=sum(len(x['pages']) for x in peers)))
  results.append(d)
(P/'support-and-coverage.json').write_text(json.dumps(results,indent=2));(P/'short-batch-witnesses.json').write_text(json.dumps(examples,indent=2));print(json.dumps(results,indent=2));print(json.dumps(examples,indent=2))
