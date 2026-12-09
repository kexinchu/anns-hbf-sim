import json,collections, pathlib,numpy as np
P=pathlib.Path('.')
rows=[json.loads(s) for s in (P/'phases.jsonl').open()]
rounds=collections.defaultdict(list);final={}
for x in rows:
 k=x['rule'],x['qi'],x['rep']
 if x['kind']=='query':final[k]=x
 else: rounds[k].append(x)
assert len(final)==4*64*3,len(final)
order=np.memmap('/home/kec23008/hbf-blockgraph-2026-11-24/order.u32',dtype='u4',mode='r')
inv=np.memmap('/home/kec23008/hbf-blockgraph-2026-11-24/inverse.u32',dtype='u4',mode='r')
graph=np.memmap('/home/kec23008/hbf-blockgraph-2026-11-24/graph.u32',dtype='u4',mode='r',shape=(10000000,64))
def stats(v):
 v=list(v);return dict(n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None,p90=float(np.percentile(v,90)) if v else None,sum=float(sum(v)))
audit=dict(repeated_paths=0,prior_paths=0,sharded_top256_exact='checked in C++ for every centroid probe')
for rule in range(4):
 for qi in range(112,176):
  a=final[rule,qi,0]
  for rep in [1,2]:
   b=final[rule,qi,rep]
   assert all(a[k]==b[k] for k in ['ids','rounds','pages','hits','steps'])
   audit['repeated_paths']+=1
old=pathlib.Path('/home/kec23008/hbf-related-pages-native-v2-2026-12-03')
for file in ['runs.jsonl','wide_related_runs.jsonl']:
 for s in (old/file).open():
  x=json.loads(s)
  if x['tile'] or x['beam']!=128 or x['width']!=64 or x['rep'] or x['query']<112 or x['extra'] not in [0,16]:continue
  if x['rule']==0 and x['extra']!=0:continue
  key=x['rule'],x['query'],0;y=final[key]
  assert x['ids']==y['ids'] and x['pages']==y['pages'],(key,'final')
  r=[z for z in rounds[key] if z['n']]
  assert len(r)==len(x['rounds'])
  for z,v in zip(r,x['rounds']):
   assert set(z['pages'])==set(v['pages']) and z['nd']==v['nd'],(key,z['step'])
  audit['prior_paths']+=1
summary={};life=[]
for rule in range(4):
 phases=collections.defaultdict(list);probes=collections.defaultdict(list)
 for qi in range(112,176):
  for rep in [1,2]:
   sums=collections.Counter()
   for r in rounds[rule,qi,rep]:
    sums.update(r.get('meta_us',{}));sums.update(r.get('payload_us',{}))
   sums.update(final[rule,qi,rep]['terminal_meta_us'])
   for k,v in sums.items():phases[k].append(v)
  for r in rounds[rule,qi,0]:
   for k,v in r.get('probe_us',{}).items():probes[k].append(v)
 if probes:
  probes['marginal_distance']=[b-a for a,b in zip(probes['distance_demand'],probes['distance_full'])]
  probes['marginal_frontier']=[b-a for a,b in zip(probes['frontier_demand'],probes['frontier_full'])]
 f=[final[rule,q,0] for q in range(112,176)]
 summary[rule]=dict(phase_us_per_query={k:stats(v) for k,v in phases.items()},probe_us_per_wave={k:stats(v) for k,v in probes.items()},recall=np.mean([x['hits']/10 for x in f]),rounds=stats(x['rounds'] for x in f),pages=stats(x['pages'] for x in f))
 if not rule:continue
 for qi in range(112,176):
  rs=rounds[rule,qi,0];basefirst={p:r['step'] for r in rounds[0,qi,0] for p in r['pages']}
  extraorigin={p:r['step'] for r in rs for p in r['pages'][r['nd']:]}
  allchosen={v:r['step'] for r in rs for v in r['chosen']}
  for r in rs:
   for p in r['pages'][r['nd']:]:
    nodes=set(map(int,order[3*p:3*p+3]));entered=nodes&set(r.get('front',[]));expanded=nodes&set(allchosen)
    life.append(dict(rule=rule,qi=qi,step=r['step'],page=p,entered=len(entered),expanded=len(expanded),first_expanded=min((allchosen[v] for v in expanded),default=None),baseline_first=basefirst.get(p),ahead_baseline=p in basefirst and r['step']<basefirst[p],absent_baseline=p not in basefirst,final_hits=len(nodes&set(final[rule,qi,0]['ids']))))
  exclusive=0;allnew=0;extra_parents=0
  for r in rs:
   parents=r['chosen'];ps=np.array(parents,dtype=np.int64)
   if not len(ps):continue
   dest=(inv[graph[ps]]//3);extra_mask=np.array([int(inv[v]//3) in extraorigin for v in parents])
   extra_parents+=int(sum(extra_mask));demand=set(r['pages'][:r['nd']]);ed=set(map(int,dest[extra_mask].ravel()));od=set(map(int,dest[~extra_mask].ravel()))
   exclusive+=len(demand& (ed-od));allnew+=len(demand&ed)
  summary[rule].setdefault('exclusive_successor_pages_per_query',[]).append(exclusive)
  summary[rule].setdefault('any_extra_parent_successor_pages_per_query',[]).append(allnew)
 for k in ['exclusive_successor_pages_per_query','any_extra_parent_successor_pages_per_query']:summary[rule][k]=stats(summary[rule][k])
 ll=[x for x in life if x['rule']==rule]
 summary[rule]['extra_page_lifetime']=dict(total=len(ll),entered=sum(x['entered']>0 for x in ll),expanded=sum(x['expanded']>0 for x in ll),ahead_baseline=sum(x['ahead_baseline'] for x in ll),absent_baseline=sum(x['absent_baseline'] for x in ll),final_top10=sum(x['final_hits']>0 for x in ll))
absrows=[json.loads(s) for s in (P/'ablation.jsonl').open()]
ablsummary={}
for kind in ['page','wave']:
 aa=[x for x in absrows if (x['skippage']==4294967295)==(kind=='wave')]
 for x in aa:
  ref=final[3,x['qi'],0];x['delta_rounds']=x['rounds']-ref['rounds'];x['delta_pages']=x['pages']-ref['pages'];x['same_ids']=x['ids']==ref['ids'];x['delta_hits']=x['hits']-ref['hits']
 equal=[x for x in aa if x['same_ids']];equalhits=[x for x in aa if x['delta_hits']==0]
 ablsummary[kind]=dict(total=len(aa),same_ids=len(equal),same_hits=len(equalhits),quality_lower=sum(x['delta_hits']<0 for x in aa),quality_higher=sum(x['delta_hits']>0 for x in aa),same_ids_round_increase=sum(x['delta_rounds']>0 for x in equal),same_ids_round_decrease=sum(x['delta_rounds']<0 for x in equal),same_ids_round_equal=sum(x['delta_rounds']==0 for x in equal),same_ids_delta_rounds=stats(x['delta_rounds'] for x in equal),same_ids_delta_pages=stats(x['delta_pages'] for x in equal),queries_with_positive_same_ids=sorted(set(x['qi'] for x in equal if x['delta_rounds']>0)),round_delta_hist=dict(collections.Counter(x['delta_rounds'] for x in equal)))
(P/'attribution_summary.json').write_text(json.dumps(dict(audit=audit,rules=summary,ablations=ablsummary),indent=2))
(P/'page_lifetime.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in life))
(P/'ablation_derived.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in absrows))
print(json.dumps(dict(audit=audit,rules=summary,ablations=ablsummary),indent=2))
