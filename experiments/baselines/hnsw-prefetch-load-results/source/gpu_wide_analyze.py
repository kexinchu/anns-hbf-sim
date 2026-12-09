from pathlib import Path
import csv,json,hashlib,socket
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;G=R/'gpu_measurements';I=G/'inputs';nw=int(np.fromfile(I/'header.bin',np.int32)[1]);nq=256
ids=np.fromfile(I/'ids.bin',np.int32).reshape(nw,40);qn=np.fromfile(I/'qn.bin',np.int32);counts=np.fromfile(I/'counts.bin',np.int32);known=np.fromfile(I/'known.bin',np.float32).reshape(nw,40);active=counts>qn
ref=np.load(R/'validation_pq8t_scores.npz');fs=ref['frontier_scores'];fo=ref['frontier_offsets'];stats={}
for k in [4,8]:
 D=G/f'wide_k{k}';qr=list(csv.DictReader(open(D/'gpu_query_times.csv')));wr=list(csv.DictReader(open(D/'gpu_wave_times.csv')));r={}
 for mode,reps in [('warm',3),('cold',1)]:
  a=np.zeros((reps,nw));sp=np.zeros((reps,nq))
  for z in wr:
   if z['mode']==mode:a[int(z['rep']),int(z['wave'])]=float(z['inline_score_us'])
  for z in qr:
   if z['mode']==mode:sp[int(z['rep']),int(z['query'])]=float(z['device_span_us'])
  a=np.median(a,axis=0);sp=np.median(sp,axis=0);extra=max(0,float((sp.sum()-a.sum())/nw));r[mode]={'active_wave_mean_us':float(a[active].mean()+extra),'all_wave_mean_us':max(float(a.mean()),float(sp.sum()/nw)),'active_stage_p95_us':float(np.quantile(a[active],.95))}
 pred=np.fromfile(D/'gpu_predictions_pq8t.bin',np.int32).reshape(nw,8);bad=[]
 for w in range(nw):
  vals=np.r_[known[w,:min(1,qn[w])],fs[fo[w]:fo[w+1]]];nodes=np.r_[ids[w,:min(1,qn[w])],ids[w,qn[w]:counts[w]]];expected=np.full(k,-1,np.int32);order=np.argsort(vals,kind='stable')[:k];expected[:len(order)]=nodes[order]
  if not np.array_equal(expected,pred[w,:k]):bad.append(w)
 r['parity']={'waves':nw,'mismatches':len(bad),'indices':bad};stats[str(k)]=r
assert all(v['parity']['mismatches']==0 for v in stats.values()),stats
p=json.loads((R/'gpu_candidate_gate_profile.json').read_text());m=p['models']['pq8t']
for tag,prefix in [('warm',''),('cold','cold_')]:
 for k,v in stats.items():m[prefix+'score_select_us_perwave_by_k'][k]=v[tag]['active_wave_mean_us']
p['candidate_standalone_wide_measurement']={'scope':'PQ8t stable merged top4/top8 from currentfrontier plus exactknownqueue0, queue tie precedence and at most onequeue slot; no gate. Actual device primitive includes queue merge; ready gate resides in replay, costs charged only on activeapprox waves. Preloadedtrace singlequery persistent integration fixture, not fullHNSW E2E.','by_k':stats,'query_prep_unchanged':True,'source_sha256':hashlib.sha256((R/'gpu_wide_score.cu').read_bytes()).hexdigest(),'validation_only':True}
p['status']='FROZEN_REMOTE_GPU_VALIDATION_GATE_WIDE_CANDIDATE';(R/'gpu_candidate_gate_wide_profile.json').write_text(json.dumps(p,indent=2));(G/'wide_summary.json').write_text(json.dumps(p['candidate_standalone_wide_measurement'],indent=2));print(json.dumps(stats,indent=2));print('SHA256',hashlib.sha256((R/'gpu_candidate_gate_wide_profile.json').read_bytes()).hexdigest())
