from bench_fusion import *
for _ in range(2):
 for name in ['baseline','recompiled']:one(name)
rows=[]
for rep in range(8):
 for name in (['baseline','recompiled'] if rep%2==0 else ['recompiled','baseline']):
  ans,r=one(name);r.update(repeat=rep);rows.append(r)
 (DEST/'recompile_control.json').write_text(json.dumps(rows,indent=2))
print('CONTROL_COMPLETE',flush=True)
