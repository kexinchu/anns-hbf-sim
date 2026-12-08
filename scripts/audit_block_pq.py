import json,pathlib,sys
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'records.json').read_text());assert len([v for v in r if v['split']=='development'])==960
keys={(v['variant'],v['beam'],v['query']):v for v in r};assert len(keys)==len(r)
for v in r:
 assert len(v['answer'])==10 and len(set(v['answer']))==10
 assert v['hbf_pages']<=v['dependency_batches']<=v['rounds']<=8192
 assert v['hbf_bytes']==4096*v['hbf_pages']
 assert v['exact_evaluations']>=v['rounds']
 if v['k']==0:assert v['exact_evaluations']==v['rounds'] and v['pruned_nodes']==0
 if v['variant']=='natural-k0':
  w=keys['reordered-k0',v['beam'],v['query']]
  for k in ['answer','recall','rounds','dependency_batches','exact_evaluations','pq_evaluations']:assert v[k]==w[k]
print('PASS',len(r),'records; resident routing page accounting; layout-invariant k0')
