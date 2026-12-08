import json,pathlib,sys,statistics
root=pathlib.Path(sys.argv[1]);rows=[]
for name in ['w1','w4','w8','copage']:
 r=json.loads((root/f'block-sift-{name}'/'report.json').read_text());q=r['queries']
 row={'variant':name,'recall':r['recall']}
 for key in ['rounds','search_batches','fetch_batches','pages','distance_evaluations','unified_service_ps','wall_seconds']:
  row[key]=statistics.mean(x[key] for x in q)
 rows.append(row)
for r in rows:
 r['diagnostic_envelope_ratio']=rows[0]['unified_service_ps']/r['unified_service_ps']
 r['round_reduction_fraction']=1-r['rounds']/rows[0]['rounds']
print(json.dumps({'results':rows,'hardware_speedup_claim':False,'matched_recall':False,'queries':4},indent=2))
