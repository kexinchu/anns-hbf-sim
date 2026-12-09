import os,sys
from pathlib import Path
method=os.environ['PROFILE_METHOD']
s=Path(__file__).with_name('run.py').read_text().split("methods=['scan128'")[0]
s=s.replace("core();mark('scan_local_top10');merge();mark('global_merge');ans=", "if PROFILE_ARM:cp.cuda.runtime.profilerStart()\n core();mark('scan_local_top10');merge();mark('global_merge')\n if PROFILE_ARM:cp.cuda.runtime.deviceSynchronize();cp.cuda.runtime.profilerStop()\n ans=")
PROFILE_ARM=False
exec(compile(s,str(Path(__file__).with_name('run.py')),'exec'))
run(q[:1024],method);run(q[:1024],method)
PROFILE_ARM=True
run(q[:1024],method)
print('PROFILE_COMPLETE',method,flush=True)
