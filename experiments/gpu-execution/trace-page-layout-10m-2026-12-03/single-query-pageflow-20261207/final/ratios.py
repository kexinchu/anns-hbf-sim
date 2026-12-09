from pathlib import Path
import json,random,statistics as st
p=Path(__file__).resolve().parent;a=json.loads((p/'analysis.json').read_text())['per_query'];d={(x['mode'],x['qi'],x['kernel']):x['device_including_reset_us'] for x in a};out=[]
for x,y in [('B','Ac'),('C','Ac'),('C','B')]:
 def ratio(path,ids):return 100*(1-sum(d[x,q,path] for q in ids)/sum(d[y,q,path] for q in ids))
 old=ratio('ffma',range(8));new=ratio('page_flow_ffma',range(8));rng=random.Random(901);v=[]
 for _ in range(4000):
  ix=[rng.randrange(8) for i in range(8)];v.append(ratio('page_flow_ffma',ix)-ratio('ffma',ix))
 v.sort();out.append(dict(comparison=x+'/'+y,ffma_reduction_pct=old,page_flow_reduction_pct=new,change_percentage_points=new-old,paired_query_bootstrap95_change_pp=[v[100],v[3899]]))
(p/'ratio_changes.json').write_text(json.dumps(out,indent=2));print(out)
