import pathlib,json,sys,statistics as st
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'records.json').read_text());metrics=['recall','rounds','dependency_batches','adj_reads','vec_reads','hbf_bytes','distance_evaluations','extra_outside_beam']
def avg(rows):return {k:st.mean(v[k] for v in rows) for k in metrics}|{'truncated':sum(v['truncated'] for v in rows)}
curves=[];selected=[]
for v in sorted({x['variant'] for x in r}):
 for b in [16,32,64,128,256]:
  curves.append({'variant':v,'beam':b,**{s:avg([x for x in r if x['variant']==v and x['beam']==b and x['split']==s]) for s in ['development','validation']}})
for t in [.9,.95,.99]:
 picks={}
 for v in sorted({x['variant'] for x in r}):
  ok=[x for x in curves if x['variant']==v and x['development']['recall']>=t and x['development']['truncated']==0]
  if ok:
   best=min(ok,key=lambda x:(x['development']['rounds'],x['beam']));picks[v]=best
 baseline=picks.get('natural-node')
 for v,best in picks.items():
  a=best['validation'];base=baseline['validation'] if baseline else None
  matched=bool(base and min(a['recall'],base['recall'])>=t and abs(a['recall']-base['recall'])<=.005)
  selected.append({'target':t,'variant':v,'beam':best['beam'],'validation':a,'matched_to_baseline':matched,'round_ratio':a['rounds']/base['rounds'] if base else None})
(p/'summary.json').write_text(json.dumps({'curves':curves,'selected':selected,'hardware_claim':False},indent=2))
print(json.dumps(selected,indent=2))
