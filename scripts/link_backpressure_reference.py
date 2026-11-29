"""Independent ordered-hot-read finite capacity recurrence; no production calls."""
def check(cfg,events,done,per_channel=64):
 serial=681 if cfg['v3'] else 852
 slots=cfg['slots'];fixed=cfg['fixed_ps'];by={};ordered={0:[],1:[]}
 assert len(events)==2*per_channel*7 and not any(e['action'].startswith('sense') for e in events)
 for e in events:
  key=e['channel'],e['id'];a=by.setdefault(key,{})
  assert e['action'] not in a
  a[e['action']]=e['ps']
  if e['action']=='cache-hit':ordered[e['channel']].append(key)
 predicted={};bubbles=0
 for ch,keys in ordered.items():
  assert len(keys)==per_channel
  ready=[];issue=[];delivery=[]
  hits=[by[k]['cache-hit'] for k in keys];assert hits==sorted(hits)
  for i,k in enumerate(keys):
   a=by[k]
   # Independent recurrence: capacity stays leased through propagation.
   t=max(a['cache-hit']+100,delivery[i-slots] if i>=slots else 0)
   s=max(t,issue[-1]+serial if issue else 0)
   d=s+serial+fixed
   assert (a['egress-ready'],a['response-issue'],a['delivered'])==(t,s,d), 'finite capacity recurrence'
   if issue:bubbles+=s-issue[-1]-serial
   ready.append(t);issue.append(s);delivery.append(d)
   predicted[k]=(t,s,d)
 assert done['elapsed_ps']==max(x[2] for x in predicted.values())
 return dict(v3=cfg['v3'],slots=slots,fixed_ps=fixed,serialization_ps=serial,
             commands=2*per_channel,aggregate_idle_ps=bubbles,final_delivery_ps=done['elapsed_ps'])

