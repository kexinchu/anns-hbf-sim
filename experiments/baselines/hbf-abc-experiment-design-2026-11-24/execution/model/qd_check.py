from hbf_model import *
from pathlib import Path
import time,json
out=[]
for mode in ('L3','P3'):
 for qd in (1,16,256,1024,4096):
  m=HBFModel(Config(mode=mode,trace_limit=0));n=16384;submitted=min(qd,n)
  m.submit_ranges([(p*PAGE,PAGE) for p in range(submitted)],known_at_ps=0)
  start=time.perf_counter()
  for _ in range(n):
   token=m.next_ready();m.release(token);del m.requests[token['id']]
   if submitted<n:
    m.submit_ranges([(submitted*PAGE,PAGE)],known_at_ps=0);submitted+=1
  out.append(dict(mode=mode,qd=qd,pages=n,model_ps=m.now_ps,bytes_s=n*PAGE/(m.now_ps/PS),wall_seconds=time.perf_counter()-start,requests_retained=len(m.requests)))
m=HBFModel(Config(trace_limit=0));start=time.perf_counter();r=m.read_ranges([(0,100000*PAGE)],destination_capacity_bytes=100000*PAGE,compact=True)
out.append(dict(mode='P3',qd='all100k',pages=100000,model_ps=m.now_ps,bytes_s=100000*PAGE/(m.now_ps/PS),wall_seconds=time.perf_counter()-start,requests_retained=len(m.requests)))
Path(__file__).with_name('qd_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
