from pathlib import Path
import json,csv,hashlib
import numpy as np
R=Path(__file__).resolve().parent;G=R/'gpu_measurements';I=G/'inputs';nw=int(np.fromfile(I/'header.bin',np.int32)[1]);nq=256
ids=np.fromfile(I/'ids.bin',np.int32).reshape(nw,40);qn=np.fromfile(I/'qn.bin',np.int32);counts=np.fromfile(I/'counts.bin',np.int32)
p=json.loads((R/'gpu_cost_profile_frozen.json').read_text());p['implementation']='Single warp actual frontier top1/top2 stable input tie, queue0 compare; one CTA fused query LUT/projection charged using device span. Trace preloaded timing fixture, conditional integration, not measured HNSW E2E.';p['timing_boundary']='prep_us is fused perquery device work; perwave device span includes loop bookkeeping. Standalone launch sensitivity retained.'
parity={};exact=[]
for k in [1,2]:
 D=G/f'warp_k{k}';qr=list(csv.DictReader(open(D/'gpu_query_times.csv')));wr=list(csv.DictReader(open(D/'gpu_wave_times.csv')));lr=list(csv.DictReader(open(D/'gpu_launch_times.csv')))
 for name in sorted({z['model'] for z in qr}):
  item={}
  for mode in ['warm','cold']:
   rows=[z for z in qr if z['model']==name and z['mode']==mode];st=[z for z in wr if z['model']==name and z['mode']==mode];reps=3 if mode=='warm' else 1
   def arr(rows,field,idx,n):
    a=np.zeros((reps,n));
    for z in rows:a[int(z['rep']),int(z[idx])]=float(z[field])
    return np.median(a,axis=0)
   prep=arr(rows,'prep_inline_us','query',nq);span=arr(rows,'device_span_us','query',nq);stage=arr(st,'inline_score_us','wave',nw)
   item[mode]=(float(prep.mean()),max(float(stage.mean()),float(span.sum()/nw)))
   if name.startswith('compact') and k==1:
    cc=np.fromfile(I/f'compact_counts{name[7:]}.bin',np.int32)
    exact.extend((mode,int(n),float(t)) for n,t in zip(cc,stage))
  if name.startswith('compact'):continue
  m=p['models'][name];m.setdefault('score_select_us_perwave_by_k',{})[str(k)]=item['warm'][1];m.setdefault('cold_score_select_us_perwave_by_k',{})[str(k)]=item['cold'][1];m['prep_us']=item['warm'][0];m['cold_prep_us']=item['cold'][0];m['score_select_us_perwave']=item['warm'][1];m['cold_score_select_us_perwave']=item['cold'][1]
  m.setdefault('launch_event_us_perwave_by_k',{})[str(k)]=float(np.mean([float(z['event_us']) for z in lr if z['model']==name]))
  ref=np.load(R/f'validation_{name}_scores.npz');fs=ref['frontier_scores'];fo=ref['frontier_offsets'];pred=np.fromfile(D/f'gpu_predictions_{name}.bin',np.int32).reshape(nw,4);bad=[]
  for w in range(nw):
   vals=fs[fo[w]:fo[w+1]];expected=ids[w,qn[w]:counts[w]][np.argsort(vals,kind='stable')][:k]
   if not np.array_equal(expected,pred[w,:len(expected)]):bad.append(w)
  parity[f'{name}_k{k}']={'mismatch':len(bad),'indices':bad}
# Favor strongest actually measured compact implementation for each count.
for mode in ['warm','cold']:
 by=p['exact_cache'][f'{mode}_by_count_us'];new={}
 for n in range(33):
  vals=[t for md,nn,t in exact if md==mode and nn==n]
  if vals:new[str(n)]=min(float(np.mean(vals)),float(by.get(str(n),1e30)))
 p['exact_cache'][f'{mode}_by_count_us']=new
 ns=np.array([int(n) for n in new]);fit=np.linalg.lstsq(np.c_[np.ones(len(ns)),ns],np.array(list(new.values())),rcond=None)[0];p['exact_cache'][f'{mode}_intercept_us']=max(0,float(fit[0]));p['exact_cache'][f'{mode}_per_vector_us']=max(0,float(fit[1]))
p['exact_cache']['scope']='Per-count minimum of measured compact warp-per-vector serialtop4 and lane-per-vector warptop1 implementations; includes lookup. Same actual resident IDs and 0/8/16/32MiB layouts.'
rows=list(csv.DictReader(open(G/'common_exact.csv')));by={}
for n in range(33):
 vals=[float(z['us']) for z in rows if int(z['count'])==n]
 if vals:by[str(n)]=float(np.mean(vals))
by['0']=0.0
p['common_exact']={'warm_by_count_us':by,'scope':'actual contiguous arrived frontier raw128D, warp-per-vector distance only, no cachelookup/topk. Conditional persistent device stage. No work at count0.'}
p['warp_parity']=parity;p['measured_source_hashes']['gpu_native_score_warp.cu']=hashlib.sha256((R/'gpu_native_score_warp.cu').read_bytes()).hexdigest();p['measured_source_hashes']['gpu_common_exact.cu']=hashlib.sha256((R/'gpu_common_exact.cu').read_bytes()).hexdigest()
(R/'gpu_cost_profile_warp_frozen.json').write_text(json.dumps(p,indent=2));print(json.dumps({'models':p['models'],'parity':{n:v['mismatch'] for n,v in parity.items()},'common':by},indent=2))
