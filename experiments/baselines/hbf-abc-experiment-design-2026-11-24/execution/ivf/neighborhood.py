from pathlib import Path
exec(Path(__file__).with_name('screen.py').read_text().split('for i,(kind,params) in enumerate(grid):')[0])
frozen=json.loads((Path(__file__).parent/'screen-v1'/'frozen.json').read_text());grid=[('B',dict(parent_probes=64,child_probes=c)) for c in (48,56)]+[('C',dict(initial=512,step=224,min_probes=960,max_probes=1408,stable=2))];rows=[]
for i,(kind,params) in enumerate(grid):
 rows.append(run_case(kind,params,64,f'neighbor{i}'));(a.out/'screen.json').write_text(json.dumps(rows,indent=2))
for kind in ('B','C'):
 candidates=sorted([r for r in rows if r['kind']==kind],key=lambda r:abs(r['recall_mean']-.96));valid=[]
 for j,choice in enumerate(candidates):
  r=run_case(kind,choice['params'],512,f'validate_{kind}_{j}');valid.append(r);(a.out/f'validation_{kind}.json').write_text(json.dumps(valid,indent=2))
  if r['recall_mean']>=.96 and r['mean_gpu_event_ms']<frozen[kind]['mean_gpu_event_ms']:
   frozen[kind]=dict(params=choice['params'],R=2048,recall_tune512=r['recall_mean'],mean_gpu_event_ms=r['mean_gpu_event_ms']);break
 (a.out/'frozen.json').write_text(json.dumps(frozen,indent=2))
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,scope='Three specified finite neighbor controls, q0:64 screen then full512 quality; no evaluation adaptation.',frozen=frozen),indent=2))
