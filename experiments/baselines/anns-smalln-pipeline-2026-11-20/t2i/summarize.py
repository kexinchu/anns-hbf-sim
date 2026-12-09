from pathlib import Path
import json,hashlib,statistics,collections
p=Path(__file__).parent
out={}
for name in ('confirm','pipeline'):
 f=p/(name+'.json')
 if not f.exists():continue
 d=json.loads(f.read_text());groups=collections.defaultdict(list)
 for r in d['rows']:
  key=(r['batch'],r['label']) if name=='confirm' else (r['batch'],r['label'],r['partition_policy'],r['parts'],r['nstreams'])
  groups[key].append(r)
 out[name]=[]
 for key,rows in groups.items():
  vals=[r['wall_ms'] for r in rows];z=dict(group=key,observations=len(rows),mean_ms=statistics.mean(vals),median_ms=statistics.median(vals),min_ms=min(vals),max_ms=max(vals),all_set_agreement=all(r['set_agreement'] for r in rows))
  if 'recall' in rows[0]:z['recall_mean']=statistics.mean(r['recall'] for r in rows)
  out[name].append(z)
 out[name+'_complete']=(name.upper()+'_COMPLETE') in (p/(name+'.log')).read_text()
out['source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.suffix in ('.py','.cu','.so','.sh')}
(p/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
