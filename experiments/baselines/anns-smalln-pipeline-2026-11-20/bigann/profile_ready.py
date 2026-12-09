"""Independent full896-query pinned-ready profile; preparation outside capture."""
import argparse,json,hashlib,sys
from pathlib import Path
import bench as b
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--choices',required=True);ap.add_argument('--label',required=True,choices=['dp','matrix']);ap.add_argument('--mode',required=True,choices=['serial','async']);ap.add_argument('--batch',type=int,default=128);ap.add_argument('--out',required=True);a=ap.parse_args()
assert b.os.environ['CUDA_VISIBLE_DEVICES']=='1'
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);assert str(out).startswith(str(b.PARENT))
p=json.loads(Path(a.choices).read_text());choices=p['choices'][str(a.batch)]
if a.label=='matrix':
 candidates=['matrix_fused','matrix_unfused'];t={b.name(tuple(r['variant'])):r['mean_ms'] for r in p['tuning'] if r['batch']==a.batch}
 label=min(candidates,key=lambda x:t[b.name(tuple(choices[x]))])
else:label='dp'
v=tuple(choices[label]);sources={n:b.sha(b.ROOT/n) for n in ['bench.py','profile_ready.py','smalln.cu','libsmalln.so','reference_kernels.cu','convert.cu']}
e=b.Engine(a.batch);e.validate(v,128,False);e.stream(v,a.mode,0,128,True)
preparation=e.prepare_ready_supply(128,896)
sys.path.insert(0,str(b.PARENT/'activity'));from activity import Activity
act=Activity(str(out/'activity.jsonl'));act.start()
try:row,answers=e.stream(v,a.mode,128,896,True,act,True,pinned_ready=True);e.sync()
finally:e.sync();act.stop()
np.save(out/'answers.npy',answers)
result=dict(complete=True,pinned_preparation=preparation,row=row,label=label,variant=list(v),query_start=128,query_count=896,batch_count=896//a.batch,answers_sha256=b.sha(out/'answers.npy'),ledger=e.ledger(),sources=sources,scope='Separate activity-instrumented full finite stream, q128:1024, seven chunks at B128; not pooled with ordinary timing')
assert np.array_equal(answers,b.REF[128:1024]);assert sources=={n:b.sha(b.ROOT/n) for n in sources}
(out/'results.json').write_text(json.dumps(result,indent=2));e.close();print('COMPLETE',a.label,a.mode,a.batch,flush=True)
