from pathlib import Path
import csv,json,hashlib,socket
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;G=R/'gpu_measurements';I=G/'inputs';nw=int(np.fromfile(I/'header.bin',np.int32)[1]);nq=256
ids=np.fromfile(I/'ids.bin',np.int32).reshape(nw,40);qn=np.fromfile(I/'qn.bin',np.int32);counts=np.fromfile(I/'counts.bin',np.int32);known=np.fromfile(I/'known.bin',np.float32).reshape(nw,40);active=counts>qn
ref=np.load(R/'validation_pq8t_scores.npz');fs=ref['frontier_scores'];fo=ref['frontier_offsets'];allstats={}
for gate in ['2','4','1e9']:
 D=G/f'gate_{gate}';qr=list(csv.DictReader(open(D/'gpu_query_times.csv')));wr=list(csv.DictReader(open(D/'gpu_wave_times.csv')));lr=list(csv.DictReader(open(D/'gpu_launch_times.csv')));r={}
 for mode,reps in [('warm',3),('cold',1)]:
  a=np.zeros((reps,nw));sp=np.zeros((reps,nq))
  for z in wr:
   if z['mode']==mode:a[int(z['rep']),int(z['wave'])]=float(z['inline_score_us'])
  for z in qr:
   if z['mode']==mode:sp[int(z['rep']),int(z['query'])]=float(z['device_span_us'])
  a=np.median(a,axis=0);sp=np.median(sp,axis=0);extra=max(0,float((sp.sum()-a.sum())/nw));r[mode]={'active_wave_mean_us':float(a[active].mean()+extra),'all_wave_mean_us':max(float(a.mean()),float(sp.sum()/nw)),'active_stage_p95_us':float(np.quantile(a[active],.95)),'loop_bookkeeping_us_per_wave':extra}
 pred=np.fromfile(D/'gpu_predictions_pq8t.bin',np.int32).reshape(nw,4);bad=[]
 for w in range(nw):
  vals=fs[fo[w]:fo[w+1]];order=np.argsort(vals,kind='stable')[:2];threshold=float(gate)*(float(known[w,0]) if qn[w] else float('inf'));expected=np.full(2,-1,np.int32)
  for k,j in enumerate(order):
   if float(vals[j])<threshold:expected[k]=ids[w,qn[w]+j]
  if not np.array_equal(expected,pred[w,:2]):bad.append(w)
 r['parity']={'waves':nw,'mismatches':len(bad),'indices':bad};r['separate_launch_event_us']=float(np.mean([float(z['event_us']) for z in lr]));allstats[gate]=r
assert all(v['parity']['mismatches']==0 for v in allstats.values()),allstats
p=json.loads((R/'gpu_candidate_gate_wide_profile.json').read_text());m=p['models']['pq8t'];old=m['score_select_us_perwave_by_k']['2']
(G/'gate_extension_summary.json').write_text(json.dumps(allstats,indent=2))
if max(v['warm']['active_wave_mean_us'] for v in allstats.values())<=old:
 print('COVERED_BY_EXISTING',old,json.dumps(allstats));raise SystemExit(0)
for tag,prefix in [('warm',''),('cold','cold_')]:
 value=max(m[prefix+'score_select_us_perwave'],max(v[tag]['active_wave_mean_us'] for v in allstats.values()));m[prefix+'score_select_us_perwave']=value;m[prefix+'score_select_us_perwave_by_k'].update({'1':value,'2':value})
p['candidate_gate_measurement']={'scope':'remote GPU1 PQ8t currentfrontier top2 threshold vs exactknownqueue0; six gates, maximum active-wave cost charged to both k1/k2; query prep unchanged; host controller graph cost remains separate/idealized','gates':allstats,'old_top2_us':old,'new_top2_us':m['score_select_us_perwave_by_k']['2'],'validation_only':True,'test_queries_used':False,'source_sha256':hashlib.sha256((R/'gpu_gate_score.cu').read_bytes()).hexdigest(),'gate_math':'double gate*double(exactqueue0) compared with float32 accumulated score, preserving Python threshold semantics; stable frontier position tie'}
p['status']='FROZEN_REMOTE_GPU_VALIDATION_GATE_CANDIDATE'
(R/'gpu_candidate_gate_wide_extended_profile.json').write_text(json.dumps(p,indent=2));(G/'gate_extension_profile_summary.json').write_text(json.dumps(p['candidate_gate_measurement'],indent=2));print(json.dumps(p['candidate_gate_measurement'],indent=2));print('SHA256',hashlib.sha256((R/'gpu_candidate_gate_wide_extended_profile.json').read_bytes()).hexdigest())
