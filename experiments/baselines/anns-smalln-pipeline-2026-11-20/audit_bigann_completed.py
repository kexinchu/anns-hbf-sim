"""CPU-only audit of completed real BIGANN small-query/pipeline main-v2."""
import argparse,hashlib,json,shutil,datetime,collections
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--reference',required=True);a=ap.parse_args();P=Path(a.root);D=P/'bigann/main-v2';j=json.loads((D/'results.json').read_text());ref=np.load(a.reference)[128:]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def name(v):return f'dp{v[1]}' if v[0]=='dp' else f'cut{v[1]}_m{v[2]}_f{v[3]}'
assert j['complete'] and 'failure' not in j and j['visible_devices']=='1' and ref.shape==(896,10) and ref.dtype==np.uint64
assert len(j['rows'])==len(j['answers'])==156 and len(j['tuning'])==232 and len(j['candidate_manifest'])==58
report=dict(pass_status=True,cpu_only=True,audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script_sha256=sha(__file__),results_sha256=sha(D/'results.json'),reference_sha256=sha(a.reference),sources=[],answers=[],summary=[],ledger=[],frozen_choices_verified=True,limitations=[])
for f,expected in j['sources'].items():
 src=P/'bigann'/f;assert sha(src)==expected;(D/'source').mkdir(exist_ok=True);dst=D/'source'/f
 if dst.exists():assert sha(dst)==expected
 else:shutil.copy2(src,dst)
 report['sources'].append(dict(file=str(dst),sha256=expected))
choices=j['choices'];known={r['name'] for r in j['candidate_manifest']};assert len(known)==58
for B in (1,8,32,128):
 t=[r for r in j['tuning'] if r['batch']==B];assert len(t)==58 and {name(r['variant']) for r in t}==known
 for r in t:
  assert r['query_start']==0 and r['count']==128 and r['repeats']==3 and len(r['batch_graph_span_ms'])==3*128//B
  assert np.all(np.isfinite(r['batch_graph_span_ms'])) and min(r['batch_graph_span_ms'])>0 and abs(np.mean(r['batch_graph_span_ms'])-r['mean_ms'])<1e-12
 families={'dp':[r for r in t if r['variant'][0]=='dp'],'matrix_unfused':[r for r in t if r['variant'][0]=='cut' and r['variant'][3]==0],'matrix_fused':[r for r in t if r['variant'][0]=='cut' and r['variant'][3]==1]}
 assert len(families['dp'])==4 and ['dp',0] in [r['variant'] for r in families['dp']]
 for fam,rr in families.items():assert min(rr,key=lambda r:r['mean_ms'])['variant']==choices[str(B)][fam]
 fused=choices[str(B)]['matrix_fused'];assert choices[str(B)]['same_mainloop_unfused']==fused[:3]+[0]
armnames={'dp','matrix_unfused','matrix_fused','same_mainloop_unfused'};seen=set();groups=collections.defaultdict(list)
pinned_matrix=min(('matrix_fused','matrix_unfused'),key=lambda lab:next(r['mean_ms'] for r in j['tuning'] if r['batch']==128 and r['variant']==choices['128'][lab]))
answerindex={r['file']:r for r in j['answers']};assert len(answerindex)==156
for r in j['rows']:
 scope,B,label,rep=r['scope'],r['batch'],r['label'],r['repeat'];mode=r.get('mode','resident');key=(scope,B,label,rep,mode);assert key not in seen;seen.add(key);assert B in (1,8,32,128) and rep in (0,1,2) and r['query_count']==896
 if scope=='resident_confirmation':
  assert label in armnames and r['query_start']==128 and r['variant']==choices[str(B)][label];tt=r['batch_graph_span_ms'];assert len(tt)==896//B and np.all(np.isfinite(tt)) and min(tt)>0
  assert r['cache']=='32MiB same-stream add before graph, outside graph';filename=f'resident_b{B}_{label}_r{rep}.npy';groups[(scope,B,label,mode)].extend(tt)
 else:
  assert scope in ('host_payload_finite_stream','pinned_ready_finite_stream') and mode in ('serial','async') and r['use_graph'] and r['ordinary_timing_instrumentation'] is False
  assert np.isfinite(r['wall_ms']) and r['wall_ms']>0 and r['cache']=='No artificial cache touch in stream endpoint; actual newly supplied payload defines cache state'
  logs=r['batch_log'];assert len(logs)==896//B
  assert [v['query_start'] for v in logs]==list(range(128,1024,B)) and all(v['query_count']==B and v['slot']==i%3 for i,v in enumerate(logs))
  if scope=='host_payload_finite_stream':
   assert not r['pinned_ready'] and label in armnames and r['variant']==name(choices[str(B)][label]);filename=f'stream_b{B}_{label}_{mode}_r{rep}.npy'
  else:
   assert r['pinned_ready'] and B==128 and label in ('dp','matrix');variant=choices['128']['dp' if label=='dp' else pinned_matrix];assert r['variant']==name(variant);filename=f'ready_b128_{label}_{mode}_r{rep}.npy'
  groups[(scope,B,label,mode)].append(r['wall_ms'])
 entry=answerindex[filename];assert (entry['batch'],entry['label'],entry['repeat'],entry['query_start'],entry['count'])==(B,label,rep,128,896)
 if mode!='resident':assert entry['mode']==mode
 arr=np.load(D/filename);assert arr.shape==(896,10) and arr.dtype==np.uint64 and np.array_equal(arr,ref) and sha(D/filename)==entry['sha256']
 report['answers'].append(dict(file=filename,sha256=entry['sha256'],query_outputs=896,reference_exact_equal=True,scope=scope,batch=B,label=label,repeat=rep,mode=mode))
expected=set()
for B in (1,8,32,128):
 for lab in armnames:
  for rep in (0,1,2):
   expected.add(('resident_confirmation',B,lab,rep,'resident'))
   for mode in ('serial','async'):expected.add(('host_payload_finite_stream',B,lab,rep,mode))
for lab in ('dp','matrix'):
 for rep in (0,1,2):
  for mode in ('serial','async'):expected.add(('pinned_ready_finite_stream',128,lab,rep,mode))
assert seen==expected
for (scope,B,label,mode),ts in sorted(groups.items()):
 mean=float(np.mean(ts));report['summary'].append(dict(scope=scope,batch=B,label=label,mode=mode,observations=len(ts),mean_ms=mean,denominator='one batch of B queries' if mode=='resident' else 'all896 queries including fill/drain',mean_service_ms_per_query=mean/(B if mode=='resident' else 896),per_repeat_stream_ms=ts if mode!='resident' else None))
for l in j['ledger']:
 B=l['batch'];before={k:v for k,v in l.items() if k not in ['after','graph_preparation','batch']};after=l['after']
 for x in (before,after):
  assert x['slots']==3 and x['common_device_ceiling_bytes']==32*1024**3 and x['sampled_device_used_bytes']<32*1024**3
  assert x['device_explicit_bytes']==3*sum(x['per_slot_device_arrays'].values())+32*1024**2
  assert x['per_slot_pinned_payload']==B*(20000*132+128+80) and x['pinned_payload_bytes']==3*x['per_slot_pinned_payload']
 for k in ('slots','per_slot_device_arrays','per_slot_pinned_payload','device_explicit_bytes','pinned_payload_bytes'):assert before[k]==after[k]
 report['ledger'].append(dict(batch=B,device_explicit_bytes=before['device_explicit_bytes'],primary_pinned_bytes=before['pinned_payload_bytes'],sampled_device_used_before=before['sampled_device_used_bytes'],sampled_device_used_after=after['sampled_device_used_bytes'],same_allocated_slots=3,graph_preparation_count=len(l['graph_preparation'])))
pin=j['pinned_ready_preparation'];assert pin['query_start']==128 and pin['query_count']==896 and pin['pinned_payload_bytes']==896*(20000*132+128) and pin['initial_pin_and_copy_ms']>0
report['pinned_ready_resources']=dict(extra_pinned_bytes=pin['pinned_payload_bytes'],extra_prepare_ms=pin['initial_pin_and_copy_ms'],total_control_pinned_bytes=pin['pinned_payload_bytes']+next(l['primary_pinned_bytes'] for l in report['ledger'] if l['batch']==128),scope='Additional host supply payload is allocated for both serial/async control only; not included in primary ring ledger, must sum for total host budget.')
report['archived_answer_arrays']=156;report['archived_query_outputs']=156*896
report['limitations']=['All156 arrays independently match original exact keys; ordinary logs prove submission coverage/slotrotation, while completion drain is supported by hash-bound returned-event synchronization and completed==count assertion, not separate per-query device completion timestamps.', 'Resident graph includes conversion where needed,distance,local/global top10 with32MiB touch before graph. It excludes staging/H2D/D2H and graph construction. Primary finite-stream wall includes actual host staging,H2D,consumption,D2H,slotwait,answercopy and final drain, no artificial touch. Do not combine their cache/timing scopes.', 'All arms retain the same3 slots and maximum FP32 conversion scratch, with half views aliasing that scratch. Recorded before/after device usage is below32GiB, not continuous hardware peak proof. CUDAgraph/runtime objects have nonidentical metadata sizes; explicit payload/scratch equality does not assert byte-identical total allocator state.', 'Pinned-ready control removes initial full896 pin+copy from endpoint, adds2,365,554,688 host pinned bytes and1452.964803ms one-time preparation; totalB128 pinned bytes3,379,394,560. It cannot substitute for primary staging-inclusive results.', 'Frozen winners minimize calibration resident graph mean over first128×3. They are strongest measured choices under that metric, not exhaustive optimization of finite-stream endpoint. Same-mainloop unfused holds matrix cfg/API rows fixed but necessarily changes score materialization and selector/merge granularity.', 'Actual overlap requires separate completed CUPTI capture. Async APIs and lower walltime alone do not certify overlap. Old main-v1 bookkeeping failure is excluded, not repaired into performance evidence.', 'Historical real candidate cohort,R20000,D128 exact semantics only. No candidate generation,NVMe/HBF supply,arrival SLO or global-optimality inference.']
(P/'AUDIT_BIGANN_MAIN_V2.json').write_text(json.dumps(report,indent=2));lines=['# Independent BIGANN main-v2 CPU audit','','PASS:156 saved answer arrays,139,776 query outputs, exact original reference. All4B×4arms×3 repetitions cover resident and serial/async streams;12 pinned-ready control rows separately pass. Calibration choices, same-mainloop pairing, slotrotation and buffer arithmetic pass. Five source/binary snapshots match result SHA.','','| Scope | B | Arm | Mode | Mean ms |','|---|---:|---|---|---:|']
for r in report['summary']:lines.append(f'| {r["scope"]} | {r["batch"]} | {r["label"]} | {r["mode"]} | {r["mean_ms"]:.6f} |')
lines+=['','Resident means are perbatch; stream/control means cover all896 queries including fill/drain.','']+['- '+v for v in report['limitations']]+[''];(P/'AUDIT_BIGANN_MAIN_V2.md').write_text('\n'.join(lines));print(json.dumps(dict(passed=True,arrays=156,query_outputs=139776,pinned_ready=report['pinned_ready_resources'])))
