from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-async-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
rows=[]
for family in ['eight_warps','eight_warps3']:
 custom=bind(DEST/('lib'+family+'.so'))
 for v in [-1,0,1,2,3,4,5]:
  measure(v,-1);rr=[]
  for rep in range(4):ans,r=measure(v,rep);r['family']=family;rows.append(r);rr.append(r)
  print(family,names[v],np.mean([r['wall_ms'] for r in rr]),np.mean([r['stages_ms']['gemm'] for r in rr]),flush=True);DEST.joinpath('eight_results.json').write_text(json.dumps(rows,indent=2))
print('COMPLETE',flush=True)
