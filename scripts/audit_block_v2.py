import json,pathlib,sys
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'records.json').read_text());assert len(r)==2560
rows={(v['variant'],v['beam'],v['query']):v for v in r};assert len(rows)==len(r)
for v in r:
 assert v['hbf_bytes']==4096*(v['adj_reads']+v['vec_reads'])
 assert 0<v['dependency_batches']<=v['rounds']<=4096
 assert len(set(v['answer']))==10
 if v['variant'].endswith('-node'):assert v['rounds']==v['dependency_batches']
 if v['variant']=='natural-node':
  w=rows['reordered-node',v['beam'],v['query']]
  for k in ['answer','rounds','dependency_batches','distance_evaluations','recall']:assert v[k]==w[k],k
print('PASS 2560 records; exact node-search invariance under layout permutation; page-byte conservation')
