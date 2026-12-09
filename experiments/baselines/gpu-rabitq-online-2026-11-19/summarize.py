from pathlib import Path
import json,re,statistics,sys
r=Path(sys.argv[1] if len(sys.argv)>1 else '/home/kexin/gpu-rabitq-online-20261119')
result={}
for dataset in ['deep','gist']:
 d=r/(dataset+'_matrix_evaluate');groups={}
 for p in d.glob('*.jsonl'):
  m=re.match(r'p(\d+)_b(\d+)_(\w+)_t(\d+)_r(\d+)',p.stem)
  if not m:continue
  probe,b,v,t,j=m.groups();data=[json.loads(x) for x in p.read_text().splitlines() if x.startswith('{')];data=[x for x in data if x['repeat']>=0]
  if len(data)!=7:continue
  key=f'b{b}_{v}_t{t}';groups.setdefault(key,[]).append({'process':int(j),'ms':statistics.median(x['ms'] for x in data),'min_ms':min(x['ms'] for x in data),'max_ms':max(x['ms'] for x in data),'recall_min':min(x['recall'] for x in data),'recall_max':max(x['recall'] for x in data),'bad_ids':sum(x['bad_ids'] for x in data)})
 result[dataset]={k:{'median_ms':statistics.median(x['ms'] for x in a),'processes':a} for k,a in sorted(groups.items())}
print(json.dumps(result,indent=2));(r/'matrix_summary.json').write_text(json.dumps(result,indent=2))
