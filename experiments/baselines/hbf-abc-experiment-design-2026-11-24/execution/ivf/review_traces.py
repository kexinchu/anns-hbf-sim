"""Stream saved first-window traces one barrier at a time; no search/GPU run."""
from pathlib import Path
import gzip,json,sys,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'model'))
from hbf_model import Config
from validate_trace import validate
out={}
for case in sorted((ROOT/'formal-main-v1').iterdir()):
 if not case.is_dir() or not (case/'config.json').exists():continue
 cfg=json.loads((case/'rows.json').read_text())[0]['model']['config'];events=[];phases=[];total=0;start=time.perf_counter()
 with gzip.open(case/'trace_r0_q4608.jsonl.gz','rt') as stream:
  for line in stream:
   item=json.loads(line)
   if item['event']=='model':events.append(item['record'])
   elif item['event']=='payload_authorized':
    check=validate(events,Config(**cfg));assert check['requests']==item['result']['segment_count']
    assert sum(e['bytes'] for e in events if e['event']=='link_start')==item['result']['delivery_bytes']
    phases.append(check);total+=len(events);events=[]
 assert not events
 out[case.name]=dict(full_first_window_checked=True,barriers=len(phases),requests=sum(p['requests'] for p in phases),model_events=total,maximum_receiver_bytes=max(p['receiver_peak_bytes'] for p in phases),wall_seconds=time.perf_counter()-start)
 print(case.name,json.dumps(out[case.name]),flush=True)
(ROOT/'REVIEW_TRACES.json').write_text(json.dumps(out,indent=2)+'\n')
