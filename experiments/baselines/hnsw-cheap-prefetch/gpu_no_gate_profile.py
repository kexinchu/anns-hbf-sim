from pathlib import Path
import csv,json,hashlib,socket
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;G=R/'gpu_measurements';I=G/'inputs';D=G/'warp_k2';nw=int(np.fromfile(I/'header.bin',np.int32)[1]);nq=256;qn=np.fromfile(I/'qn.bin',np.int32);counts=np.fromfile(I/'counts.bin',np.int32);active=counts>qn
qr=list(csv.DictReader(open(D/'gpu_query_times.csv')));wr=list(csv.DictReader(open(D/'gpu_wave_times.csv')));stats={}
for mode,reps in [('warm',3),('cold',1)]:
 a=np.zeros((reps,nw));sp=np.zeros((reps,nq))
 for z in wr:
  if z['model']=='pq8t' and z['mode']==mode:a[int(z['rep']),int(z['wave'])]=float(z['inline_score_us'])
 for z in qr:
  if z['model']=='pq8t' and z['mode']==mode:sp[int(z['rep']),int(z['query'])]=float(z['device_span_us'])
 a=np.median(a,axis=0);sp=np.median(sp,axis=0);extra=max(0,float((sp.sum()-a.sum())/nw));stats[mode]={'active_wave_mean_us':float(a[active].mean()+extra),'all_wave_mean_us':max(float(a.mean()),float(sp.sum()/nw))}
ids=np.fromfile(I/'ids.bin',np.int32).reshape(nw,40);pred=np.fromfile(D/'gpu_predictions_pq8t.bin',np.int32).reshape(nw,4);ref=np.load(R/'validation_pq8t_scores.npz');fo=ref['frontier_offsets'];fs=ref['frontier_scores'];bad=[]
for w in range(nw):
 vals=fs[fo[w]:fo[w+1]];expected=np.full(2,-1,np.int32);order=np.argsort(vals,kind='stable')[:2];expected[:len(order)]=ids[w,qn[w]:counts[w]][order]
 if not np.array_equal(expected,pred[w,:2]):bad.append(w)
assert not bad,bad
p=json.loads((R/'gpu_candidate_gate_wide_profile.json').read_text());m=p['models']['pq8t']
for tag,prefix in [('warm',''),('cold','cold_')]:
 value=stats[tag]['active_wave_mean_us'];m[prefix+'score_select_us_perwave']=value;m[prefix+'score_select_us_perwave_by_k'].update({'1':value,'2':value})
p['candidate_no_gate_measurement']={'scope':'Existing actually measured remote warp_k2 PQ8t frontier-only top2 output IDs, no threshold filtering and no queue participation in ranking. Kernel also computes an unused knownqueue comparison flag; retaining that cost is conservative. No new measurement or inferred speedup. Active-wave means charge loop bookkeeping; k1 also conservatively pays top2. Queryprep unchanged; wide K4/K8 fields retained only for their standalone use.','stats':stats,'validation_waves':nw,'stable_frontier_top2_mismatches':0,'measurement_source_sha256':{str(x.relative_to(R)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [R/'gpu_native_score_warp.cu',D/'gpu_query_times.csv',D/'gpu_wave_times.csv',D/'gpu_predictions_pq8t.bin']},'requires_policy':'explicit no_gate=True, not finite gate=1e9, which can differ for zero reference or extreme scores'}
p['status']='FROZEN_REMOTE_GPU_VALIDATION_NO_GATE_CANDIDATE';(R/'gpu_candidate_no_gate_profile.json').write_text(json.dumps(p,indent=2));print(json.dumps(p['candidate_no_gate_measurement'],indent=2));print('SHA256',hashlib.sha256((R/'gpu_candidate_no_gate_profile.json').read_bytes()).hexdigest())
