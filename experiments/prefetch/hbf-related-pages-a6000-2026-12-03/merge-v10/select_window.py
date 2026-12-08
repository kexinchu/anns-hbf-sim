import json,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
items=[];ref=None
for frames,batch in [(2048,1024),(8192,1024),(16384,1024),(16384,4096)]:
 rs=[json.loads(l) for l in (p/('tune-%d-%d.jsonl'%(frames,batch))).open()]
 assert len(rs)==4 and {r['query'] for r in rs}==set(range(48,52))
 signature=[{k:r[k] for k in ['query','k','ids','pages','demand_pages','rounds','recall']} for r in rs]
 if ref is None:ref=signature
 assert signature==ref
 items.append(dict(frames=frames,batch=batch,latency_ms=st.mean(r['latency_ps'] for r in rs)/1e9,
                   merge_ms=st.mean(r['merge_ps'] for r in rs)/1e9,score_ms=st.mean(r['score_ps'] for r in rs)/1e9))
best=min(items,key=lambda r:r['latency_ms'])
(p/'window_selection.json').write_text(json.dumps(dict(candidates=items,chosen=best,all_development_searches_equal=True,physical_queue_per_stack=2048),indent=2))
(p/'selected_window.cfg').write_text('%d %d\n'%(best['frames'],best['batch']))
print(json.dumps(dict(candidates=items,chosen=best),indent=2))
