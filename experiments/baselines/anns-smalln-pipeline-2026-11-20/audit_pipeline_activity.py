"""Independent CPU output and interval audit. Does not import the production analyzer."""
from pathlib import Path
import json,hashlib,datetime,collections
import numpy as np
P=Path(__file__).resolve().parent;D=P/'t2i';OLD=P.parent/'anns-distance-shapes-2026-11-19/t2i'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
j=json.loads((D/'pipeline.json').read_text());f=json.loads((D/'frozen.json').read_text());inp=np.load(OLD/'evaluation_inputs.npz');sizes=inp['sizes'];gt=inp['gt'];assert len(j['rows'])==270 and len(j['tuning'])==32
report=dict(pass_status=True,cpu_only=True,audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script_sha256=sha(__file__),pipeline_sha256=sha(D/'pipeline.json'),outputs=[],pipeline_summary=[],activity=[],limitations=[])
seen=set();grouped=collections.defaultdict(list);mem={}
for B in (128,1024):
 for policy in ('query','list'):
  eligible=[r for r in j['tuning'] if r['batch']==B and r['policy']==policy and r['nstreams']==2];assert len(eligible)==4 and all(len(r['wall_ms'])==2 for r in eligible);assert min(eligible,key=lambda r:np.median(r['wall_ms']))==j['selected'][str(B)][policy]
 for r in [r for r in j['rows'] if r['batch']==B]:
  lab,policy,parts,streams,rep,lo=r['label'],r['partition_policy'],r['parts'],r['nstreams'],r['repeat'],r['lo'];key=(B,lab,policy,parts,streams,rep,lo);assert key not in seen;seen.add(key);assert rep in (0,1,2) and lo in range(0,2048,B) and streams in (1,2)
  assert r['set_agreement'] and np.isfinite(r['wall_ms']) and r['wall_ms']>0 and len(r['partitions'])==parts and r['device_allocated_bytes']<32*1024**3
  if parts==1:assert policy=='query' and streams==1
  else:sel=j['selected'][str(B)][policy];assert parts==sel['parts'] and lab==sel['label']
  fn=D/f'answers_pipe_{B}_{lo}_{lab}_{policy}_{parts}_{streams}_{rep}.npy';out=np.load(fn);ref=np.load(OLD/f'answers_b{B}_{lo}_scan128_r0.npy');route=np.load(OLD/f'routes_b{B}_{lo}.npy');assert out.shape==(B,10) and np.array_equal(np.sort(out,axis=1),np.sort(ref,axis=1)) and all(len(set(a))==10 for a in out)
  assert r['route_sha256']==hashlib.sha256(route.tobytes()).hexdigest()
  assert r['useful_pairs']==int(np.sum(sizes[route]))
  descriptors=[]
  for part,p in enumerate(r['partitions']):
   assert p['spec']==f[str(B)][lab];bm,bn,_,_=p['shape'];sb=p['selector_tile'];counts=np.bincount((route[part*(B//parts):(part+1)*(B//parts)] if policy=='query' else route).ravel(),minlength=4096)
   if policy=='list':counts=counts*(np.arange(4096)%parts==part)
   paircount=int(np.sum(counts*sizes));tasks=int(np.sum(((counts+bm-1)//bm)*((sizes+bn-1)//bn)))
   assert p['query_count']==(B//parts if policy=='query' else B) and p['useful_pairs']==paircount and p['logical_tile_count']==tasks and p['tile_capacity_pairs']==tasks*bm*bn
   assert p['score_bytes']==(0 if p['spec'][1] else paircount*4)
   partialbytes=int(np.sum(counts*((sizes+sb-1)//sb)))*10*12;assert p['partial_top10_bytes']==partialbytes
   descriptors.append({k:p[k] for k in ['query_count','spec','shape','selector_tile','useful_pairs','logical_tile_count','tile_capacity_pairs','score_bytes','partial_top10_bytes']})
  assert r['score_bytes']==sum(p['score_bytes'] for p in r['partitions']) and r['tile_capacity_pairs']==sum(p['tile_capacity_pairs'] for p in r['partitions'])
  mk=(B,lab,policy,parts,rep,lo)
  if mk in mem:assert mem[mk]==descriptors
  else:mem[mk]=descriptors
  report['outputs'].append(dict(file=fn.name,sha256=sha(fn),query_outputs=B,reference_set_equal=True,route_hash_equal=True,recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(out,gt[lo:lo+B])]))))
  grouped[(B,lab,policy,parts,streams)].append(r)
expected=set()
for B in (128,1024):
 jobs={('cut_sep','query',1,1),('cut_fused','query',1,1)}
 # Driver includes best unpartitioned separately for selected labels, de-duplicated.
 jobs={(z['label'],'query',1,1) for z in j['selected'][str(B)].values()}
 for policy,z in j['selected'][str(B)].items():
  for streams in (1,2):jobs.add((z['label'],policy,z['parts'],streams))
 for lab,policy,parts,streams in jobs:
  for rep in range(3):
   for lo in range(0,2048,B):expected.add((B,lab,policy,parts,streams,rep,lo))
assert seen==expected
for key,rr in sorted(grouped.items()):
 B,lab,policy,parts,streams=key;assert len(rr)==3*2048//B;report['pipeline_summary'].append(dict(batch=B,label=lab,policy=policy,parts=parts,streams=streams,observations=len(rr),mean_batch_wall_ms=float(np.mean([r['wall_ms'] for r in rr])),query_outputs=3*2048))
report['pipeline_answer_files']=len(report['outputs']);report['pipeline_query_outputs']=sum(r['query_outputs'] for r in report['outputs'])
attrs=json.loads((D/'attributes.json').read_text());assert len(attrs['rows'])==24 and len({(r['library'],r['cfg'],r['fused']) for r in attrs['rows']})==24
assert all(r['dynamic_shared_status']==r['carveout_status']==r['get_attributes_status']==0 for r in attrs['rows'])
report['attributes']=dict(source_sha256=sha(D/'attributes.json'),configurations=24,all_status_zero=True,scope=attrs['scope'],limit='Recorded runtime attribute queries, not independent execution by this CPU audit; repeated attribute-call timing/serialization remains a separate control.')
# Independent activity method: split at all timestamps and accumulate integer
# difference arrays, then integrate boolean masks. No production sweep reuse.
def activity(path):
 rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()];sums=[r for r in rows if r['type']=='summary'];assert len(sums)==1;s=sums[0];assert s['complete'] and s['errors']==s['dropped_records']==s['invalid_timestamps']==0
 rec=[r for r in rows if r['type'] in ('kernel','memcpy')];assert len({r['device'] for r in rec})==1 and s['kernel_records']==sum(r['type']=='kernel' for r in rec) and s['memcpy_records']==sum(r['type']=='memcpy' for r in rec)
 markers={r['label']:r['timestamp_ns'] for r in rows if r['type']=='host_marker'};assert len(markers)==sum(r['type']=='host_marker' for r in rows);start,end=markers['endpoint_start'],markers['endpoint_end'];assert end>start
 kinds=collections.defaultdict(list);streams=collections.defaultdict(list);fullbytes=collections.Counter();sumdur=collections.Counter()
 for r in rec:
  assert 0<r['start_ns']<=r['end_ns'];a,b=max(start,r['start_ns']),min(end,r['end_ns'])
  if b<=a:continue
  kind='kernel' if r['type']=='kernel' else {1:'h2d',2:'d2h',8:'d2d'}.get(r['copy_kind'],'other_copy');kinds[kind].append((a,b));sumdur[kind]+=b-a
  if kind=='kernel':streams[(r['context'],r['stream'])].append((a,b))
  elif a==r['start_ns'] and b==r['end_ns']:fullbytes[kind]+=r['bytes']
 stages=[]
 for label,t in markers.items():
  if label.startswith('host_staging_begin '):
   e=markers['host_staging_end '+label.split(' ',1)[1]];assert e>=t
   a,b=max(start,t),min(end,e)
   if b>a:stages.append((a,b))
 stages.sort();assert all(a[1]<=b[0] for a,b in zip(stages,stages[1:]))
 allints=[x for xs in kinds.values() for x in xs]+stages;bounds=np.array(sorted({start,end,*[v for x in allints for v in x]}),dtype=np.int64);dt=np.diff(bounds)
 def mask(xs):
  delta=np.zeros(len(bounds),np.int64)
  for a,b in xs:delta[np.searchsorted(bounds,a)]+=1;delta[np.searchsorted(bounds,b)]-=1
  count=np.cumsum(delta);assert count[-1]==0 and count.min()>=0;return count[:-1]>0
 masks={k:mask(kinds[k]) for k in ['kernel','h2d','d2h','d2d','other_copy']};k=masks['kernel'];copy=masks['h2d']|masks['d2h']|masks['d2d']|masks['other_copy'];km=np.zeros(len(dt),np.int32)
 for xs in streams.values():km+=mask(xs)
 flags=dict(kernel_union=k,h2d_union=masks['h2d'],d2h_union=masks['d2h'],all_copy_union=copy,all_activity_union=k|copy,kernel_h2d_overlap=k&masks['h2d'],kernel_d2h_overlap=k&masks['d2h'],kernel_any_copy_overlap=k&copy,kernel_multistream_overlap=km>=2,no_recorded_kernel_or_copy=~(k|copy))
 ms={name:float(dt[yes].sum())/1e6 for name,yes in flags.items()};check=json.loads(path.with_suffix('.overlap.json').read_text());assert check['source_sha256']==sha(path) and abs(check['span_ms']-(end-start)/1e6)<1e-9
 for key,v in ms.items():assert abs(check['interval_ms'].get(key,0)-v)<1e-9,(path,key,check['interval_ms'].get(key),v)
 assert dict(fullbytes)==check['fully_contained_copy_bytes']
 for key,v in sumdur.items():assert abs(check['activity_duration_sum_ms'][key]-v/1e6)<1e-9
 assert abs(sum(z['summed_ms'] for z in check['kernels'].values())-sumdur['kernel']/1e6)<1e-7
 host=None
 if stages:
  hm=mask(stages);host=dict(chunks=len(stages),duration_ms=sum(b-a for a,b in stages)/1e6,overlap_h2d_ms=float(dt[hm&masks['h2d']].sum())/1e6,overlap_kernel_ms=float(dt[hm&k].sum())/1e6);h=check['host_staging'];assert h['observed_chunks']==host['chunks'] and abs(h['marker_duration_sum_ms']-host['duration_ms'])<1e-9
  for key in ('overlap_h2d_ms','overlap_kernel_ms'):assert abs(h[key]-host[key])<1e-9
 return dict(file=str(path.relative_to(P)),sha256=sha(path),span_ms=(end-start)/1e6,interval_ms=ms,host_staging=host,copy_bytes=dict(fullbytes),captured_kernel_count=s['kernel_records'],captured_copy_count=s['memcpy_records'],errors=0,drops=0,independent_intervals_equal=True)
paths=sorted(D.glob('activity_*.jsonl'))+sorted((P/'bigann').glob('profile-*/activity.jsonl'));assert len(paths)==30
for path in paths:report['activity'].append(activity(path))
refpath=P/'bigann/main-v2/resident_b128_dp_r0.npy';prev=json.loads((P/'AUDIT_BIGANN_MAIN_V2.json').read_text());prior=next(r for r in prev['answers'] if r['file']==refpath.name);assert sha(refpath)==prior['sha256'];bref=np.load(refpath)
report['bigann_profile_answers']=[]
for path in sorted((P/'bigann').glob('profile-*/results.json')):
 j=json.loads(path.read_text());d=path.parent;assert j['complete'] and j['query_start']==128 and j['query_count']==896 and j['batch_count']==7;out=np.load(d/'answers.npy');assert np.array_equal(out,bref) and sha(d/'answers.npy')==j['answers_sha256'];r=j['row'];assert r['query_count']==896 and [z['query_start'] for z in r['batch_log']]==list(range(128,1024,128))
 for source,h in j['sources'].items():assert sha(P/'bigann'/source)==h
 trace=next(t for t in report['activity'] if t['file']==str((d/'activity.jsonl').relative_to(P)));assert trace['copy_bytes']['h2d']==896*(20000*132+128) and trace['copy_bytes']['d2h']==896*10*8
 if d.name.startswith('profile-warm'):assert j['full_range_warm']['query_count']==896
 report['bigann_profile_answers'].append(dict(directory=d.name,answer_sha256=j['answers_sha256'],exact_equal=True,query_outputs=896,instrumented_wall_ms=r['wall_ms'],activity_marker_span_ms=trace['span_ms'],scope=j['scope']))
assert len(report['bigann_profile_answers'])==10
control=json.loads((D/'control.json').read_text());cs=json.loads((D/'control_summary.json').read_text());assert control['complete'] and cs['complete'] and len(control['rows'])==54
cseen=set();cg=collections.defaultdict(list);cm={};report['control_answers']=[]
for r in control['rows']:
 v,lo,parts,streams,rep=r['variant'],r['lo'],r['parts'],r['nstreams'],r['repeat'];key=(v,lo,parts,streams,rep);assert key not in cseen;cseen.add(key)
 assert v in ('original','once_interleave','once_prepare_all') and lo in (0,1024) and rep in range(3) and (parts,streams) in ((1,1),(2,1),(2,2))
 fn=D/f'answers_control_{v}_{lo}_{parts}_{streams}_{rep}.npy';aa=np.load(fn);rr=np.load(OLD/f'answers_b1024_{lo}_scan128_r0.npy');rt=np.load(OLD/f'routes_b1024_{lo}.npy');assert aa.shape==(1024,10) and np.array_equal(np.sort(aa,axis=1),np.sort(rr,axis=1)) and all(len(set(a))==10 for a in aa)
 assert r['route_sha256']==hashlib.sha256(rt.tobytes()).hexdigest() and r['device_allocated_bytes']<32*1024**3
 desc=[{k:p[k] for k in ('query_count','spec','shape','selector_tile','useful_pairs','logical_tile_count','tile_capacity_pairs','score_bytes','partial_top10_bytes')} for p in r['partitions']]
 mk=(lo,parts)
 if mk in cm:assert desc==cm[mk]
 else:cm[mk]=desc
 assert all(p['spec']==f['1024']['cut_sep'] for p in r['partitions'])
 assert sum(p['useful_pairs'] for p in r['partitions'])==int(np.sum(sizes[rt])) and r['score_bytes']==sum(p['score_bytes'] for p in r['partitions'])
 cg[(v,parts,streams)].append(r['wall_ms']);report['control_answers'].append(dict(file=fn.name,sha256=sha(fn),query_outputs=1024,reference_set_equal=True,route_hash_equal=True))
report['control_summary']=[]
for r in cs['rows']:
 vals=cg[(r['variant'],r['parts'],r['streams'])];assert len(vals)==r['observations']==6 and abs(float(np.mean(vals))-r['mean_ms'])<1e-10 and abs(float(np.median(vals))-r['median_ms'])<1e-10;report['control_summary'].append(r)
# Reparse saved original/once SASS; compare per-function instruction text independently.
for suffix in ('smalln','smalln_resources'):
 sections=[]
 for extra in ('','_once'):
  raw=(D/f'libcutlass_{suffix}{extra}.so.sass').read_text();ss={}
  for part in raw.split('Function : ')[1:]:
   symbol=part.splitlines()[0].strip();ss[symbol]='\n'.join(line.strip() for line in part.splitlines()[1:] if '/*' in line or '.headerflags' in line)
  sections.append(ss)
 check=next(r for r in cs['device_code_checks'] if r['resource']==suffix);assert sections[0]==sections[1] and len(sections[0])==check['kernel_count']==17
 assert [{k:hashlib.sha256(v.encode()).hexdigest() for k,v in ss.items()} for ss in sections]==check['hashes']
report['control_sass']=dict(original_once_device_sass_equal=True,kernels_per_library=17,scope='CPU parse of archived cuobjdump text; no independent binary disassembly on this host.')
summary=json.loads((D/'summary.json').read_text());assert summary['confirm_complete'] and summary['pipeline_complete']
report['t2i_source_hashes']={}
for name,h in summary['source_sha256'].items():
 assert sha(D/name)==h,(name,h,sha(D/name));report['t2i_source_hashes'][name]=h
report['control_answer_files']=54;report['control_query_outputs']=54*1024

report['limitations']=['T2I270 pipeline arrays/61,440 query outputs independently match original sets. Per-run route hashes equal archived original routes; pipeline does not separately archive routes for every repetition, so source runtime array assertions remain part of route evidence.', 'Same policy/part count serial/async has identical deterministic task geometry,score/partial sizes and plan allocation formulas; sampled allocator/device totals may differ. Do not claim byte-identical runtime allocator state or equal resources across query-vs-list policies.', 'All30 captures pass independent integer interval integration and0errors/drops. Hoststaging-H2D overlap and kernel-H2D overlap are separate. Intersections count concurrent intervals, not utilization, causal speedup attribution or capacity.', 'BIGANN warm profiles cover full896 payload warmup before capture. Original cold-control profiles are retained separately. Instrumented wall/marker spans do not replace ordinary191.017ms async DP endpoint.', 'Pinned-ready adds extrahostmemory/preparation outside control. Ready overlap is not evidence of same overlap in staging-inclusive primary stream.', 'T2I20 profile captures source asserts output correctness, but no separate per-profile output arrays are archived. Main and pipeline outputs are independently stored/checked; profiling answer assertion has narrower archive evidence.', 'Original binary attribute query statuses all0. Final once-attribute/preprepared B1024 controls pass output/route/resource checks and retain identical device SASS. Their bounded negative result does not prove an intrinsic GPU concurrency limit.']
(P/'AUDIT_PIPELINE_ACTIVITY.json').write_text(json.dumps(report,indent=2));lines=['# Independent pipeline and activity checkpoint','','PASS: T2I270 pipeline answers/61,440 query outputs, all frozen selections and task/score/partial resource geometry. All30 CUPTI traces independently match interval calculations. All10 BIGANN profile answers match previously audited original reference. Original-library24 attribute-query configurations report success.','','| B | Method | Policy | Parts | Streams | Mean endpoint ms |','|---:|---|---|---:|---:|---:|']
for r in report['pipeline_summary']:lines.append(f'| {r["batch"]} | {r["label"]} | {r["policy"]} | {r["parts"]} | {r["streams"]} | {r["mean_batch_wall_ms"]:.6f} |')
lines+=['','## Final paired B1024 controls','','All54 control arrays /55,296 query outputs independently match original sets, routes match original hashes, and identical task/scratch geometry holds within each partition policy across serial/async and all three wrapper variants. Both original/once device-code dumps agree per kernel. These paired controls are separate from earlier31.782ms confirmation timing.','','| Variant | Parts | Streams | Mean endpoint ms |','|---|---:|---:|---:|']
for r in report['control_summary']:lines.append(f'| {r["variant"]} | {r["parts"]} | {r["streams"]} | {r["mean_ms"]:.6f} |')
lines+=['','## Evidence limits','']+['- '+v for v in report['limitations']]+[''];(P/'AUDIT_PIPELINE_ACTIVITY.md').write_text('\n'.join(lines));print(json.dumps(dict(passed=True,pipeline_arrays=270,pipeline_outputs=report['pipeline_query_outputs'],activity_traces=30,profile_outputs=8960)))
