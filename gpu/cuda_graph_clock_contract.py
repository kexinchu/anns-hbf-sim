"""Detect host enqueue gaps; verify capture excludes them without losing work."""
import cupy as cp, json, time, os, subprocess
from cuda_clock import record_external
uuid=os.environ.get('CUDA_VISIBLE_DEVICES','');assert uuid.startswith('GPU-')
for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines():
 f=[x.strip() for x in line.split(',')]
 if f[0]==uuid:assert int(f[1])==os.getpid(),'device busy'
x=cp.arange(128,dtype='float32');y=cp.empty_like(x)
k=cp.RawKernel('extern "C" __global__ void twice(const float*x,float*y){int i=threadIdx.x;y[i]=2*x[i];}','twice')
k((1,),(128,),(x,y));cp.cuda.runtime.deviceSynchronize()
samples=[]
for capture in (False,True):
 for delay in (0.,.03):
  stream=cp.cuda.Stream(non_blocking=True);begin=cp.cuda.Event();end=cp.cuda.Event()
  with stream:
   if capture:stream.begin_capture()
   if capture:record_external(begin,stream)
   else:begin.record(stream)
   time.sleep(delay);k((1,),(128,),(x,y))
   if capture:record_external(end,stream)
   else:end.record(stream)
   if capture:
    g=stream.end_capture();g.launch(stream)
  end.synchronize();ms=cp.cuda.get_elapsed_time(begin,end)
  assert bool(cp.all(y==2*x));samples.append({'capture':capture,'host_sleep_s':delay,'event_ms':ms})
assert samples[1]['event_ms']>=20, 'uncaptured negative control did not expose host delay'
assert samples[3]['event_ms']<10, 'captured timestamps retained host delay'
report={'passed':True,'samples':samples,'device_uuid':uuid}
# Instrumentation floor is reported, never silently subtracted from kernel time.
empty=[]
for _ in range(3):
 stream=cp.cuda.Stream(non_blocking=True);begin=cp.cuda.Event();end=cp.cuda.Event()
 with stream:
  stream.begin_capture();record_external(begin,stream);record_external(end,stream)
  g=stream.end_capture();g.launch(stream)
 end.synchronize();empty.append(cp.cuda.get_elapsed_time(begin,end))
report.update({'empty_capture_event_ms':empty,'interpretation':'instrumentation floor only; no latency subtraction or HBM calibration'})
print(json.dumps(report,indent=2))
