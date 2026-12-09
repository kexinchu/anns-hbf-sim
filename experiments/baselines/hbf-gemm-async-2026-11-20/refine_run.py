from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-async-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
names.update({6:'async_prefetch_A_only',7:'async_prefetch_B_only'});rows=[]
for family,vs in [('compact',[-1,2,3,4,5]),('vector_lane1',[-1,0,1,2,3,4,5]),('one_sided',[-1,5,6,7])]:
 custom=bind(DEST/('lib'+family+'.so'))
 for v in vs:
  measure(v,-1);rr=[]
  for rep in range(4):ans,r=measure(v,rep);r['family']=family;rows.append(r);rr.append(r)
  print(family,names[v],np.mean([r['wall_ms'] for r in rr]),np.mean([r['stages_ms']['gemm'] for r in rr]),flush=True);DEST.joinpath('refine_results.json').write_text(json.dumps(rows,indent=2))
print('COMPLETE',flush=True)
