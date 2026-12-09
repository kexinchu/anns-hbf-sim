"""T2I single actual path. GPU work: run only after receiving the GPU1 window."""
import os,sys
from pathlib import Path
requested=os.environ.get('PROFILE_METHOD','grouped_fast_1024')
batch=int(os.environ.get('PROFILE_B','1024'))
root=Path('/dev/shm/kec23008-anns-distance-shapes-20261119/t2i')
filename='run_fast.py' if 'fast' in requested else 'run.py'
s=(root/filename).read_text().split('\nmethods=')[0]
# The target scripts derive ROOT from __file__, so bind it to their real source.
__file__=str(root/filename)
exec(compile(s,str(root/filename),'exec'))
run(q[:batch],requested);run(q[:batch],requested);cp.cuda.runtime.deviceSynchronize()
sys.path.insert(0,str(root.parent/'activity'))
from activity import Activity
path=root/f'activity_{requested}_b{batch}.jsonl';capture=Activity(path)
capture.start()
try:
 capture.mark('CPU_query_begin')
 ans,routes,r=run(q[:batch],requested)
 cp.cuda.runtime.deviceSynchronize();capture.mark('CPU_top10_complete')
finally:
 cp.cuda.runtime.deviceSynchronize();capture.stop()
ref=np.load(root/f'answers_b{batch}_0_scan128_r0.npy')
assert all(set(a)==set(b) for a,b in zip(ans,ref))
assert np.array_equal(routes,np.load(root/f'routes_b{batch}_0.npy'))
(root/f'activity_{requested}_b{batch}_endpoint.json').write_text(json.dumps(dict(diagnostic=r,IDs_and_routes_agree=True,scope='CUPTI-instrumented diagnostic, not ordinary benchmark time'),indent=2))
print('ACTIVITY_COMPLETE',path,flush=True)
