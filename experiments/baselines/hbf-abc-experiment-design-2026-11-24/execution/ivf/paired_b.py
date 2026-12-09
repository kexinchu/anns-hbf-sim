from pathlib import Path
exec(Path(__file__).with_name('screen.py').read_text().split('for i,(kind,params) in enumerate(grid):')[0])
frozen=json.loads((Path(__file__).parent/'neighborhood-v1'/'frozen.json').read_text());rows=[]
run_case('B',dict(parent_probes=64,child_probes=64),64,'warmup')
for rep in range(2):
 for child in ((56,64) if rep==0 else (64,56)):
  r=run_case('B',dict(parent_probes=64,child_probes=child),512,f'paired_child{child}_r{rep}');r['repeat']=rep;rows.append(r);(a.out/'rows.json').write_text(json.dumps(rows,indent=2))
choices=[]
for child in (48,56,64):
 rr=[r for r in rows if r['params']['child_probes']==child]
 if rr:choices.append(dict(params=rr[0]['params'],R=2048,recall_tune512=float(np.mean([r['recall_mean'] for r in rr])),mean_gpu_event_ms=float(np.mean([r['mean_gpu_event_ms'] for r in rr]))))
frozen['B']=min([r for r in choices if r['recall_tune512']>=.96],key=lambda r:r['mean_gpu_event_ms']);(a.out/'frozen.json').write_text(json.dumps(frozen,indent=2));(a.out/'complete.json').write_text(json.dumps(dict(complete=True,choices=choices,frozen=frozen,scope='Same final source B56/B64, two rotated repetitions over complete512 tune; no evaluation-based tuning.'),indent=2))
