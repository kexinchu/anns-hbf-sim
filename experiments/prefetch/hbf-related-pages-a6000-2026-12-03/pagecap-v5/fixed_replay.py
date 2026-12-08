"""Conditional small-group replay; preserves v4 graph-wave navigation exactly."""
import json,statistics,collections,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('model',P/'analyze.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
samples=collections.defaultdict(list)
for l in (P/'small_micro.jsonl').open():
 r=json.loads(l);samples[r['pages'],r['kind']].append(r['us'])
means={k:statistics.median(v) for k,v in samples.items()}
refs={(r['query'],r['related']):r for r in json.loads((P/'fixed_trace_costs.json').read_text())}
tracepath=P/'fixed_native_traces.jsonl'
if not tracepath.exists():
 with tracepath.open('w') as out:
  for line in Path('/dev/shm/hbf-related-pages-retry-v4-20261203/traces.jsonl').open():
   r=json.loads(line)
   if r['tile']==0 and r['version']==3 and r['rep']==0 and (r['query'],r['related']) in refs:out.write(line)
results=[];diff=0; checked=set()
for line in tracepath.open():
 tr=json.loads(line);ref=refs[tr['query'],tr['related']];assert tr['recall']==ref['recall'] and tr['pages']==ref['pages']
 for group in (1,3,5,9,17):
  for buffers in (1,2):
   # Both buffer capacity and active IO are finite: max(group,17) is NOT used.
   # At most group page reads in flight; two groups may be resident/in compute.
   for lat in (3,20,50):
    total=0;distance=0;chunks=0
    for w in tr['rounds']:
     sizes=[min(group,len(w['pages'])-i) for i in range(0,len(w['pages']),group)]
     rr=dict(pages=w['pages'],parts=[dict(n=n,compute_us=means[n,1]) for n in sizes])
     # Call C++ directly: non-overlap flag in old wrapper would combine all pages.
     import ctypes as ct
     pg=(ct.c_uint32*len(rr['pages']))(*rr['pages']);ss=(ct.c_int*len(sizes))(*sizes);cc=(ct.c_double*len(sizes))(*[means[n,1] for n in sizes])
     span=m._fn(pg,len(rr['pages']),ss,cc,len(sizes),buffers,lat,3000,group,512)
     assert span>=0
     checkkey=(group,buffers,lat)
     if checkkey not in checked and len(w['pages'])>100:
      if buffers==2:reference=m.pipeline_reference(rr,1,lat,3000,group,512)[0]
      else:
       off=0;reference=0
       for n in sizes:
        reference+=m.read(w['pages'][off:off+n],lat,3000,group,512)+means[n,1];off+=n
      assert abs(reference-span)<1e-6,(checkkey,reference,span)
      checked.add(checkkey);diff+=1
     total+=span;distance+=sum(means[n,0] for n in sizes);chunks+=len(sizes)
    results.append(dict(query=tr['query'],related=tr['related'],group=group,buffers=buffers,lat_us=lat,recall=ref['recall'],pages=ref['pages'],search_rounds=ref['rounds'],io_groups=chunks,distance_us=distance,residual_us=ref['residual_ms']*1000,modeled_us=ref['residual_ms']*1000+total))
assert len(results)==64*5*2*3,len(results)
(P/'fixed_replay_audit.json').write_text(json.dumps(dict(independent_model_cases=diff,trace_queries=64,quality_source='unchanged archived v4 traces',micro_source='new warm A6000 kernels; not whole-search timing'),indent=2))
(P/'fixed_replay_per_query.json').write_text(json.dumps(results))
groups=collections.defaultdict(list)
for r in results:groups[r['related'],r['group'],r['buffers'],r['lat_us']].append(r)
summary=[]
for (rel,group,buffers,lat),rs in groups.items():
 d=dict(related=rel,group=group,buffers=buffers,lat_us=lat,queries=len(rs))
 for k in ('recall','pages','search_rounds','io_groups','distance_us','residual_us','modeled_us'):d[k]=statistics.mean(r[k] for r in rs)
 summary.append(d)
(P/'fixed_replay_summary.json').write_text(json.dumps(summary,indent=2))
for r in summary:
 if r['lat_us']==20 and r['related']==0:print(r)
