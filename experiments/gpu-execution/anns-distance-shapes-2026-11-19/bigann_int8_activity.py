"""Independent CUPTI wrapper; does not modify the frozen full-run source."""
import os,sys,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'activity'))
from activity import Activity
base=root/'bigann_int8.py';source=base.read_text()
old="stage(128);resident();st.synchronize();cp.cuda.runtime.profilerStart()"
new="stage(128);resident();st.synchronize();activity_capture=Activity(os.environ['INT8_ACTIVITY_PATH']);activity_capture.start();activity_capture.mark('CPU_resident_begin')"
assert source.count(old)==1;source=source.replace(old,new)
old='finally:cp.cuda.runtime.profilerStop()'
new="finally:st.synchronize();activity_capture.mark('CPU_resident_complete');activity_capture.stop()"
assert source.count(old)==1;source=source.replace(old,new)
path=Path(os.environ['INT8_ACTIVITY_PATH']);assert not path.exists()
meta=dict(base_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),executed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),scope='One warmed resident batch: conversion/norms, INT8 GEMM, eligible keys, top10. No H2D/D2H or CPU candidate generation. Activity-instrumented diagnostic, not ordinary wall.')
path.with_suffix('.wrapper.json').write_text(json.dumps(meta,indent=2))
exec(compile(source,str(base),'exec'),{'__name__':'__main__','__file__':str(base),'Activity':Activity})
