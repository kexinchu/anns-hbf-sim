from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-async-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
unroll={0:basecl}
for f in [2,5]:
 z=bind(DEST/('libunroll'+str(f)+'.so'));z.set_carveout.argtypes=[C.c_int];z.set_carveout(50);unroll[f]=z
rows=[]
for f,z in unroll.items():basecl=z;measure(-1,-1)
for rep in range(12):
 for f in ([0,2,5] if rep%2==0 else [5,2,0]):
  basecl=unroll[f];ans,r=measure(-1,rep);r.update(unroll=f);rows.append(r)
 DEST.joinpath('unroll_results.json').write_text(json.dumps(rows,indent=2));print('paired',rep,[(r['unroll'],r['wall_ms'],r['stages_ms']['gemm']) for r in rows[-3:]],flush=True)
print('COMPLETE',flush=True)
