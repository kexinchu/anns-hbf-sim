from pathlib import Path
import json,socket,hashlib
import numpy as np,cupy as cp
from bounded_select import BoundedWorkspace
from radix_select_preallocated import RadixWorkspace
assert socket.gethostname()=='kexin-server'
O=Path(__file__).parent/'resident6';rows=[]
for qi in (1793,2817):
 a=np.load(O/f'bounded_actual6_scores_q{qi}.npy');x=cp.asarray(a)
 for k in (20000,60000):
  works=[RadixWorkspace(len(a),k),BoundedWorkspace(len(a),k)];captured=[];row=dict(qid=qi,n=len(a),k=k,score_sha256=hashlib.sha256(a.tobytes()).hexdigest())
  for name,w in zip(('baseline','bounded'),works):
   pool=cp.cuda.MemoryPool();stream=cp.cuda.Stream(non_blocking=True)
   with cp.cuda.using_allocator(pool.malloc):
    w(x);cp.cuda.Device().synchronize()
    with stream:stream.begin_capture();w(x);graph=stream.end_capture()
   captured.append((name,w,pool,stream,graph))
  times={name:[] for name in ('baseline','bounded')}
  for rep in range(21):
   for name,w,pool,stream,graph in (captured if rep%2==0 else captured[::-1]):
    start=cp.cuda.Event();end=cp.cuda.Event();start.record(stream);graph.launch(stream);end.record(stream);end.synchronize();times[name].append(float(cp.cuda.get_elapsed_time(start,end)))
  assert np.array_equal(cp.asnumpy(works[0].out),cp.asnumpy(works[1].out))
  row.update(times=times,median_ms={name:float(np.median(t[1:])) for name,t in times.items()},output_order_equal=True,capture_pools_reserved={name:pool.total_bytes() for name,w,pool,stream,graph in captured});rows.append(row);print(json.dumps(row),flush=True)
(O/'bounded_selection_matched_timing.json').write_text(json.dumps(dict(rows=rows,scope='Both captured graphs, alternating execution order, warm device data, selector only, no artificial cache flush. 20 measurements after first launch.'),indent=2))
