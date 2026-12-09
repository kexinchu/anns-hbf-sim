"""Independent full trace accounting using separately-tested range validator."""
from pathlib import Path
import json,gzip,sys,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'model'))
from hbf_model import Config
from validate_trace import validate
out={}
for kind in 'ABC':
 p=ROOT/'formal-suite-v5'/f'{kind}-trace32';summary=json.loads((p/'summary.json').read_text());buffers={m:[] for m in summary['models']};pending={m:0 for m in buffers};stats={m:dict(events=0,requests=0,barriers=0,peak_receiver=0,delivery_bytes=0) for m in buffers}
 with gzip.open(p/'model-events-first-window.jsonl.gz','rt') as stream:
  for line in stream:
   row=json.loads(line);m=row['model'];buffers[m].append(row);stats[m]['events']+=1
   if row['event']=='request':pending[m]+=1
   elif row['event']=='release':
    pending[m]-=1;assert pending[m]>=0
    if not pending[m]:
     v=validate(buffers[m],Config(**summary['models'][m]['config']));stats[m]['requests']+=v['requests'];stats[m]['barriers']+=1;stats[m]['peak_receiver']=max(stats[m]['peak_receiver'],v['receiver_peak_bytes']);stats[m]['delivery_bytes']+=sum(x['bytes'] for x in buffers[m] if x['event']=='link_start');buffers[m]=[]
 assert all(not x for x in buffers.values())
 for m,s in stats.items():assert s['delivery_bytes']==summary['models'][m]['counters']['delivery_bytes']==summary['windows'][0]['actual_union_delivery_bytes']
 out[kind]=dict(scope=summary['full_event_scope'],models=stats,pass_=True);print(kind,json.dumps(out[kind]),flush=True)
(ROOT/'REVIEW_TRACES.json').write_text(json.dumps(out,indent=2)+'\n')
