import os,sys,json
from pathlib import Path
method=os.environ['PROFILE_METHOD'];batch=int(os.environ.get('PROFILE_B','1024'));filename='run_fast.py' if 'fast' in method else 'run.py'
s=Path(__file__).with_name(filename).read_text().split('\nmethods=')[0]
exec(compile(s,str(Path(__file__).with_name(filename)),'exec'))
run(q[:batch],method);run(q[:batch],method);cp.cuda.runtime.deviceSynchronize()
cp.cuda.runtime.profilerStart();ans,route,r=run(q[:batch],method);cp.cuda.runtime.deviceSynchronize();cp.cuda.runtime.profilerStop()
Path(f'timeline_{method}_b{batch}_stages.json').write_text(json.dumps(r,indent=2))
print('TIMELINE_COMPLETE',method,batch,flush=True)
