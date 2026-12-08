"""Remote-only fixed-demand sensitivity. No new GPU work or physical HBF claims."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,time,resource
from pathlib import Path
assert socket.gethostname()=='kexin-server'
resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
resource.setrlimit(resource.RLIMIT_CPU,(600,600))
import numpy as np
from legacy_simulate import simulate
R=Path('/home/kexin/ivf-shared-layout-2026-11-18')
D=R/'bottleneck_migration_screen_v1'
assert not D.exists();D.mkdir()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def ah(a):return hashlib.sha256(a.tobytes()).hexdigest()
M=R/'resident8/ordinary_entrypoint_performance_membership.json'
P=R/'ordinary_custom64_summary.json'
A=R/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json'
L=Path('/data/bigann1b-gate/imi-layout.npz')
F=R/'resident6/validation2000_routes.npz'
assert sha(M)=='3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020'
assert sha(R/'legacy_simulate.py')=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
m=load(M);p=load(P);audit=load(A);qids=m['uniform_query_ids'];assert len(qids)==len(set(qids))==64
assert not set(qids)&set(m['stress_query_ids'])
layout=np.load(L);offsets=layout['offsets'];counts=layout['counts'];routes=np.load(F)
rows=[];bindings={str(x):sha(x) for x in (M,P,A,L,F,R/'legacy_simulate.py',Path(__file__))}
profiles={'base':(2.72,24000.),'bandwidth_2x':(2.72,48000.),'bandwidth_half':(2.72,12000.),'bandwidth_sixteenth':(2.72,1500.),'sense_half':(1.36,24000.),'sense_2x':(5.44,24000.),'sense_4x':(10.88,24000.)}
(D/'protocol.json').write_text(json.dumps(dict(profiles=profiles,producer_time_factors=[1.,.5,.25],source_sha256=sha(__file__),input_sha256=bindings,scope='Existing exposed64; actual fixed candidates. Independent hardware sensitivity, not SSD profiles; virtual producer acceleration, no actual acceleration or online switching.'),indent=2))
start=time.monotonic()
for bits in (6,8):
 name=f'ordinary_serving_sample64_{bits}_custom_v1';d=R/f'resident{bits}'/name;actual=load(d/'results.json')
 assert actual['complete'] and actual['config']['qids']==qids
 assert sha(d/'results.json')==p['configs'][str(bits)]['result_sha256']==audit[name]['result_sha256']
 bindings[str(d/'results.json')]=sha(d/'results.json')
 for qi in qids:
  timings=[r for r in actual['rows'] if r['qid']==qi];prior=[r for r in audit[name]['rows'] if r['qid']==qi]
  assert len(timings)==len(prior)==3 and len({r['positions_sha256'] for r in prior})==1
  zpath=d/f'q{qi}_pass0.npz';z=np.load(zpath);pos=z['positions'];cells=z['cells'];ends=z['ends']
  bindings[str(zpath)]=sha(zpath)
  assert np.array_equal(cells,routes['probes'][qi]) and np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])])
  assert ah(pos)==prior[0]['positions_sha256'] and all(t['positions_i32_sha256']==ah(pos) for t in timings)
  group=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[group];sc=cells[group]
  addr=(sc%2).astype('i8')*(1<<50)+offsets[sc].astype('i8')*4096+local*132
  pages=np.unique(np.r_[addr//4096,(addr+131)//4096]);assert len(pages)==prior[0]['raw_pages']
  req={int(x):4096 for x in pages};bank=np.bincount(pages%256,minlength=256);channel=np.bincount(pages%16,minlength=16)
  pu=1000*float(np.median([t['wall_ms'] for t in timings]));assert pu==1000*p['configs'][str(bits)]['query_medians'][str(qi)]['wall_ms']
  row=dict(qid=qi,bits=bits,P_us=pu,pages=len(pages),strict_recall=prior[0]['strict_recall'],positions_sha256=ah(pos),npz_sha256=sha(zpath),models={})
  for label,(tr,bw) in profiles.items():
   assert time.monotonic()-start<600
   x=simulate([req],banks=256,channels=16,tr=tr,cbw=bw,slots=2,full=True,outstanding=32)
   assert x['senses']==len(pages)
   if label=='base':assert abs(x['service_us']-prior[0]['hbf_service_us'])<1e-7
   row['models'][label]=dict(H_us=x['service_us'],sense_work_lb_us=float(bank.max())*tr,channel_work_lb_us=float(channel.max())*4096/bw)
  rows.append(row)
 print('CONFIG_DONE',bits,flush=True)
def paired(a):
 a=np.asarray(a,dtype=float);mu=float(a.mean());e=1.96*float(a.std(ddof=1))/np.sqrt(len(a))
 return dict(mean_us=mu,descriptive_normal95_us=[mu-e,mu+e])
by={(r['bits'],r['qid']):r for r in rows};summary=[]
for label in profiles:
 for factor in (1.,.5,.25):
  arms={};arrays={}
  for bits in (6,8):
   rr=[by[bits,q] for q in qids];pv=np.array([r['P_us']*factor for r in rr]);hv=np.array([r['models'][label]['H_us'] for r in rr]);arrays[bits]=pv+hv
   arms[str(bits)]=dict(P_mean_us=float(pv.mean()),H_mean_us=float(hv.mean()),serial_prefix_mean_us=float((pv+hv).mean()),producer_larger_queries=int((pv>hv).sum()),hbf_larger_queries=int((hv>pv).sum()),mean_query_H_fraction=float(np.mean(hv/(pv+hv))),sense_work_lb_mean_us=float(np.mean([r['models'][label]['sense_work_lb_us'] for r in rr])),channel_work_lb_mean_us=float(np.mean([r['models'][label]['channel_work_lb_us'] for r in rr])))
  diff=arrays[8]-arrays[6];best_fixed=min(float(arrays[6].mean()),float(arrays[8].mean()))
  summary.append(dict(profile=label,producer_time_factor=factor,arms=arms,eight_minus_six=paired(diff),eight_faster_queries=int((diff<0).sum()),six_faster_queries=int((diff>0).sum()),hindsight_dual_index_saving_vs_best_fixed_us=best_fixed-float(np.minimum(arrays[6],arrays[8]).mean())))
base=[x for x in summary if x['profile']=='base' and x['producer_time_factor']==1][0]
gapP=base['arms']['8']['P_mean_us']-base['arms']['6']['P_mean_us'];gapH=base['arms']['6']['H_mean_us']-base['arms']['8']['H_mean_us']
for path,h in bindings.items():assert sha(path)==h
result=dict(complete=True,queries=64,profiles=profiles,source_sha256=sha(__file__),input_sha256=bindings,elapsed_s=time.monotonic()-start,rows=summary,base_break_even_abstract_H_multiplier=gapP/gapH,quality={str(b):dict(mean_strict_recall=float(np.mean([by[b,q]['strict_recall'] for q in qids])),fraction_recall_ge_09=float(np.mean([by[b,q]['strict_recall']>=.9 for q in qids]))) for b in (6,8)},scope='Model perturbation on64 paired actual candidate sets with prior GPU timing. Serial candidate-ready prefix only. No routing/frontend/rawGPU/queueing, no throughput or physicalSSD/HBF claim. Hindsight dual-index choice uses outcome knowledge and cannot fit both corpora in8GB; not deployable controller gain. Uniform producer scaling hypothetical, not proof of ALU or GPU-memory bottleneck.')
(D/'per_query.json').write_text(json.dumps(rows,indent=2));(D/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
