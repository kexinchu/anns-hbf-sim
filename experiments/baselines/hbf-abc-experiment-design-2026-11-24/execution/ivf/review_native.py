"""Independent saved-artifact checks; no GPU or search execution."""
import pathlib,json,hashlib,gzip,sys,collections
import numpy as np
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'model'))
from hbf_model import Config
from validate_trace import validate
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
gp=R.parent/'shared/gt-v3/exact_l2_ids.npy';gt=np.load(gp)
out={'scope':'Native IVF128 unique queries x3 repetitions x2 conditional models; actual GPU event envelopes, not kernel-only or real HBF end-to-end','cases':{},'candidate_boundary_differences':[]}
for mode in ['L3','P3']:
 d=R/'native-formal-v1'/mode;cfg=json.load(open(d/'config.json'));rows=json.load(open(d/'rows.json'));done=json.load(open(d/'complete.json'));assert done['complete'] and len(rows)==12
 assert cfg['gt_sha256']==sha(gp)
 for name,key in [('native_formal.py','source_sha256'),('engine.py','helper_sha256'),('ivf_kernels.cu','kernel_sha256'),('hbf_model.py','model_sha256')]:assert sha(d/'loaded-source'/name)==cfg[key]
 clocks={};results=[]
 for r in rows:
  rep,lo=r['repeat'],r['lo'];z=np.load(d/f'answers_r{rep}_q{lo}.npz');base=np.load(R/'native-quality4096'/f'answers_r0_q{lo}.npz');a=np.load(R/'formal-main-v1'/'A-P3'/f'answers_r0_q{lo}.npz')
  ids,dist,can=z['ids'],z['distances'],z['candidates'];assert ids.shape==dist.shape==(32,10) and can.shape==(32,2048)
  assert np.all((can>=0)&(can<10004480)) and np.all((ids>=0)&(ids<10004480)) and np.isfinite(dist).all() and np.all(np.diff(dist,axis=1)>=0)
  assert all(len(set(x))==10 and set(x)<=set(c) for x,c in zip(ids,can))
  rec=np.array([len(set(x)&set(y))/10 for x,y in zip(ids,gt[lo:lo+32])]);assert np.array_equal(rec,z['recall']) and abs(rec.mean()-r['recall_mean'])<1e-12
  assert np.array_equal(ids,base['ids']) and np.array_equal(dist,base['distances'])
  changed=[lo+i for i,(x,y) in enumerate(zip(can,base['candidates'])) if set(x)!=set(y)]
  out['candidate_boundary_differences'].extend(dict(mode=mode,rep=rep,query=q) for q in changed)
  read_ps=sum(x['completed_ps']-x['submitted_ps'] for x in r['read_phases']);delta=r['logical_window_ps']-read_ps-int(r['gpu_event_envelopes_ms']*1e9);assert -33<=delta<=0,(mode,rep,lo,delta)
  assert r['logical_completed_ps']==clocks.get(rep,0)+r['logical_window_ps'];clocks[rep]=r['logical_completed_ps']
  assert len(r['read_phases'])==32
  for j,p in enumerate(r['read_phases']):
   assert p['query']==lo+j and p['potential_address_known_ps']<=p['submitted_ps']<=p['completed_ps']
   assert p['range_count']==2048 and p['delivery_bytes']==4194304
   ranges=np.array([(int(i)*2048,2048) for i in can[j]],dtype=np.int64)
   assert hashlib.sha256(ranges.tobytes()).hexdigest()==p['range_sha256']
  assert r['raw_requested_bytes']==134217728 and r['logical_memory_peak']<=8*1024**3
  m=r['model'];assert not m['performance_ready'] and not m['hardware_calibrated'] and m['config']['link_bytes_s']==3_000_000_000_000
  assert m['now_ps']==r['read_phases'][-1]['completed_ps']<=r['logical_completed_ps']
  assert m['counters']['delivery_bytes']==(lo-4608+32)*2048*2048
  results.append(dict(rep=rep,lo=lo,recall=float(rec.mean()),gpu_event_ms=r['gpu_event_envelopes_ms'],read_completion_path_ms=read_ps/1e9,conditional_ms=r['logical_window_ps']/1e9,clock_rounding_ps=delta,custom_A_ids_equal=bool(np.array_equal(ids,a['ids'])),custom_A_distances_equal=bool(np.array_equal(dist,a['distances'])),custom_A_max_distance_error=float(np.max(np.abs(dist-a['distances']))),budget_bytes=r['logical_memory_peak']))
 # Trace is the first window only; retain bounded independent checker state.
 buf=[];pending=0;events=0;requests=0;delivery=0;barriers=0;peak=0
 with gzip.open(d/'trace_r0_q4608.jsonl.gz','rt') as f:
  for line in f:
   x=json.loads(line);buf.append(x);events+=1
   if x['event']=='request':pending+=1;delivery+=x['wire_bytes']
   elif x['event']=='release':
    pending-=1
    if pending==0:
     v=validate(buf,Config(mode=mode));requests+=v['requests'];peak=max(peak,v['receiver_peak_bytes']);buf=[];barriers+=1
 assert not buf and pending==0 and requests==65536 and delivery==134217728
 out['cases'][mode]=dict(windows=results,sources_and_groundtruth_hashes_pass=True,all_final_ids_distances_equal_functional=True,trace=dict(scope=[4608,4640],events=events,requests=requests,delivery_bytes=delivery,drained_batches=barriers,peak_receiver_bytes=peak,pass_=True))
 print(mode,'pass',flush=True)
tie=json.load(open(R/'native_formal_candidate_boundary_audit.json'))['rows'];assert len(tie)==len(out['candidate_boundary_differences'])==10
for p,t in zip(out['candidate_boundary_differences'],tie):
 assert all(p[k]==t[k] for k in ['mode','rep','query'])
 assert t['max_symmetric_score_spread']==0 and len(set(t['formal_only_fp64_adc']+t['quality_only_fp64_adc']))==1
 lo=4608+((p['query']-4608)//32)*32; qi=p['query']-lo
 formal=np.load(R/'native-formal-v1'/p['mode']/f"answers_r{p['rep']}_q{lo}.npz")['candidates'][qi]; quality=np.load(R/'native-quality4096'/f'answers_r0_q{lo}.npz')['candidates'][qi]
 assert set(formal)-set(quality)==set(t['formal_only']) and set(quality)-set(formal)==set(t['quality_only'])
out['tie_evidence']='Saved CPU FP64 ADC boundary score audit has exact equality; independently checked row correspondence and values, not rerun against full codebook.'
d=R/'isolation-native-v1';s=[json.loads(x) for x in (d/'gpu_samples.jsonl').read_text().splitlines()];c=json.load(open(d/'completion.json'));assert c['returncode']==0
counts=[len([a for a in r['apps'].splitlines() if a.strip()]) for r in s];assert max(counts)<=1
out['isolation']={'samples':len(s),'max_sampled_contexts':max(counts),'scope':'finite sampling, no proof against intersample work'}
out['pass']=True;(R/'NATIVE_REVIEW.json').write_text(json.dumps(out,indent=2)+'\n')
print('PASS',len(out['candidate_boundary_differences']),'tied candidate differences')
