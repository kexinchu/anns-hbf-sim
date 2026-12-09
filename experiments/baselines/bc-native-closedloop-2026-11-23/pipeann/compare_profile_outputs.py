from pathlib import Path
import json,hashlib,statistics,struct
r=Path('/home/kec23008/bc-native-closedloop-20261123');sel=json.loads((r/'final-v1-selection.json').read_text());matrix=json.loads((r/'final-v1-test.json').read_text());out=r/'analysis-final-v1/pipeann';detail=[];summary=[]
def rows(f):return [json.loads(x) for x in f.read_text().splitlines()]
p=(r/'data/profile.fbin').read_bytes();t=(r/'data/test.fbin').read_bytes();assert struct.unpack('<II',p[:8])==(32,128);assert struct.unpack('<II',t[:8])==(1024,128);assert p[8:]==t[8:8+32*128*4]
for name,data in [('profile',p),('test',t)]:assert hashlib.sha256(data).hexdigest()==sel['data_sha256']['data/'+name+'.fbin']
for k,v in sel['selected'].items():
 if v['case']['family']!='pipeann':continue
 args=v['case']['args'];L=args[args.index('--L')+1];pr=rows(r/'final-v1-profiles'/('profile-'+k)/f'native.L{L}.jsonl');stats=[]
 for c in matrix['cases']:
  if c['features'].get('selected_key')!=k:continue
  rr=rows(r/'final-v1-test'/c['id']/f'native.L{L}.jsonl')[:32];b=c['features']['block'];pairs=[]
  for x,y in zip(rr,pr):
   z=dict(selected_key=k,block=b,query_row=x['query_row'],ids_equal=x['ids']==y['ids'],distances_equal=x['distances']==y['distances'],timing_bytes=x['native_ios']*4096,profile_bytes=y['requested_bytes'],timing_wrapper_us=x['end_us']-x['begin_us'],profile_wrapper_us=y['end_us']-y['begin_us']);pairs.append(z);detail.append(z)
  stats.append(dict(block=b,ordered_ids_different=sum(not z['ids_equal'] for z in pairs),ordered_distances_different=sum(not z['distances_equal'] for z in pairs),read_bytes_different=sum(z['timing_bytes']!=z['profile_bytes'] for z in pairs),profile_mean_wrapper_div_same_query_timing_mean=sum(z['profile_wrapper_us'] for z in pairs)/sum(z['timing_wrapper_us'] for z in pairs)))
 summary.append(dict(selected_key=k,blocks=stats))
z=dict(query_mapping='Verified profile.fbin exactly equals first32 test query payloads; both SHA256 match frozen selection.',results=summary,scope='Profile has32queries/full event tracing, timing has1024query batches and different run times. Same-query observed latency ratios expose perturbation but do not isolate trace-only overhead; do not compare profile batch QPS against full test throughput.')
(out/'profile-timing-output-differences.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in detail));(out/'profile-timing-comparison.json').write_text(json.dumps(z,indent=2)+'\n');print(json.dumps({'configs':len(summary),'query_pairs':len(detail)}))
