"""Actual CPU IVF-PQ candidates -> online EventLab -> independent exact reranking."""
import copy,gzip,hashlib,json,os,pathlib,platform,subprocess,sys
import faiss
import numpy as np
from haven_payload_oracle import audit
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"scripts"))
from haven_frames_reference import audit as audit_frames
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
assert faiss.__version__=='1.16.0' and np.__version__=='2.4.6'
faiss.omp_set_num_threads(1)
# Separate RNG streams; queries are neither training points nor indexed rows.
train=np.random.default_rng(81201).integers(0,256,(16384,128),dtype=np.uint8)
base=np.random.default_rng(81202).integers(0,256,(1024,128),dtype=np.uint8)
queries=np.random.default_rng(81203).integers(0,256,(2,128),dtype=np.uint8)
for name,array in [('train',train),('base',base),('queries',queries)]:
 (out/(name+'.u8.gz')).write_bytes(gzip.compress(array.tobytes(),mtime=0))
data=out/'base.bin';query=out/'queries.bin';data.write_bytes(base.tobytes());query.write_bytes(queries.tobytes())
index=faiss.IndexIVFPQ(faiss.IndexFlatL2(128),128,16,16,8)
index.cp.seed=81204;index.pq.cp.seed=81205
index.train(train.astype('float32'));assert index.is_trained
index.add(base.astype('float32'));assert index.ntotal==1024 and index.code_size==16
faiss.write_index(index,str(out/'index.faiss'))
restored=faiss.read_index(str(out/'index.faiss'))
# Independent scalar integer ground truth, not Faiss distance/reconstruction.
ground=[];all_scores=[]
for q in queries.tolist():
 scores={i:sum((int(x)-int(y))**2 for x,y in zip(v,q)) for i,v in enumerate(base.tolist())}
 all_scores.append(scores);ground.append(sorted((v,i) for i,v in scores.items())[:10])
flat=faiss.IndexFlatL2(128);flat.add(base.astype('float32'));flat_d,flat_i=flat.search(queries.astype('float32'),10)
for j in range(2):
 assert list(map(float,flat_d[j]))==[float(d) for d,i in ground[j]]
 assert all(all_scores[j][int(i)]==float(d) for i,d in zip(flat_i[j],flat_d[j]))
(out/'ground-truth.json').write_text(json.dumps(ground)+'\n')
cases=[];negative=0
for nprobe in [1,4]:
 index.nprobe=nprobe;restored.nprobe=nprobe
 distances,ids=index.search(queries.astype('float32'),32)
 d2,i2=restored.search(queries.astype('float32'),32)
 assert np.array_equal(ids,i2) and np.array_equal(distances,d2)
 jobs=ids.tolist();assert all(len(set(row))==32 and all(0<=i<1024 for i in row) for row in jobs)
 refs=[{i:all_scores[j][i] for i in row} for j,row in enumerate(jobs)]
 raw=''.join(' '.join(map(str,row))+'\n' for row in jobs)
 (out/f'nprobe-{nprobe}.input').write_text(raw)
 (out/f'nprobe-{nprobe}-pq.json').write_text(json.dumps(dict(ids=jobs,approximate_distances=distances.tolist()))+'\n')
 env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')}
 args=[exe,'2','4','10000','u8-128',str(data),str(query),'--per-job-queries']
 r=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=180,env=env)
 (out/f'nprobe-{nprobe}.stdout').write_text(r.stdout);(out/f'nprobe-{nprobe}.stderr').write_text(r.stderr)
 (out/f'nprobe-{nprobe}.status.json').write_text(json.dumps(dict(exit_code=r.returncode))+'\n');assert r.returncode==0,r.stderr
 rows=[json.loads(l) for l in r.stdout.splitlines()];results=audit(rows,jobs,128,1,reference_scores=refs)
 # Same native candidate IDs and real query/base bytes, new bounded online path.
 bounded_args=args.copy();bounded_args[3]='mac32-stream-frames2-v1'
 bounded=subprocess.run(bounded_args,input=raw,text=True,capture_output=True,timeout=180,env=env)
 (out/f'nprobe-{nprobe}-frames.stdout').write_text(bounded.stdout);(out/f'nprobe-{nprobe}-frames.stderr').write_text(bounded.stderr)
 (out/f'nprobe-{nprobe}-frames.status.json').write_text(json.dumps(dict(exit_code=bounded.returncode))+'\n');assert bounded.returncode==0,bounded.stderr
 bounded_rows=[json.loads(line) for line in bounded.stdout.splitlines()]
 peak=audit_frames(bounded_rows,jobs,128,1,slots=2,qd=4,reference_scores=refs);assert peak==2
 bounded_results={r['job']:r['topk'] for r in bounded_rows if r['event']=='result'}
 assert bounded_results==results
 for incorrect in [copy.deepcopy(refs),[{i:all_scores[1-j][i] for i in row} for j,row in enumerate(jobs)]]:
  if incorrect==refs:incorrect[0][jobs[0][0]]+=1
  try:audit_frames(bounded_rows,jobs,128,1,reference_scores=incorrect)
  except AssertionError:negative+=1
  else:raise AssertionError('bounded wrong-query/score oracle accepted')
 if nprobe==1:
  wrong=subprocess.run(bounded_args,input=raw,text=True,capture_output=True,timeout=180,env=dict(env,HAVEN_PAYLOAD_FAULT='wrong_page'))
  (out/'frames-wrong-page.stdout').write_text(wrong.stdout);(out/'frames-wrong-page.stderr').write_text(wrong.stderr)
  (out/'frames-wrong-page.status.json').write_text(json.dumps(dict(exit_code=wrong.returncode))+'\n');assert wrong.returncode==0,wrong.stderr
  try:audit_frames([json.loads(l) for l in wrong.stdout.splitlines()],jobs,128,1,reference_scores=refs)
  except AssertionError:negative+=1
  else:raise AssertionError('bounded wrong-page data accepted')
 # Explicit stage transport model through the real IVF-PQ candidate closure.
 link_cases=[]
 for rate in [1,47]:
  link_env=dict(env,HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS=str(rate))
  link=subprocess.run(bounded_args,input=raw,text=True,capture_output=True,timeout=180,env=link_env)
  stem=f'nprobe-{nprobe}-packed-{rate}'
  (out/(stem+'.stdout')).write_text(link.stdout);(out/(stem+'.stderr')).write_text(link.stderr)
  (out/(stem+'.status.json')).write_text(json.dumps(dict(exit_code=link.returncode))+'\n');assert link.returncode==0,link.stderr
  link_rows=[json.loads(line) for line in link.stdout.splitlines()]
  profile=dict(stage_link_model='packed-v1',stage_link_gbps=rate)
  assert audit_frames(link_rows,jobs,128,1,reference_scores=refs,**profile)==2
  assert {x['job']:x['topk'] for x in link_rows if x['event']=='result'}==results
  wrong_query=[{i:all_scores[1-j][i] for i in row} for j,row in enumerate(jobs)]
  try:audit_frames(link_rows,jobs,128,1,reference_scores=wrong_query,**profile)
  except AssertionError:negative+=1
  else:raise AssertionError('packed link wrong query accepted')
  link_cases.append(dict(model='packed-v1',GBps=rate,exact_answers=True,full_pipeline_audit=True))
  if nprobe==1 and rate==47:
   wrong=subprocess.run(bounded_args,input=raw,text=True,capture_output=True,timeout=180,env=dict(link_env,HAVEN_PAYLOAD_FAULT='wrong_page'))
   (out/'packed-wrong-page.stdout').write_text(wrong.stdout);(out/'packed-wrong-page.stderr').write_text(wrong.stderr)
   (out/'packed-wrong-page.status.json').write_text(json.dumps(dict(exit_code=wrong.returncode))+'\n');assert wrong.returncode==0,wrong.stderr
   try:audit_frames(list(map(json.loads,wrong.stdout.splitlines())),jobs,128,1,reference_scores=refs,**profile)
   except AssertionError:negative+=1
   else:raise AssertionError('packed link wrong-page data accepted')
 recalls=[]
 for j in range(2):
  expected=sorted((all_scores[j][i],i) for i in jobs[j])[:10]
  assert results[j][:10]==[list(x) for x in expected]
  truth={i for d,i in ground[j]};recall=len(truth & {i for d,i in results[j][:10]})/10
  # Exact rerank can recover exactly the GT IDs present in the candidate set for this fixture.
  # Canonical (distance, ID) order makes coverage equality valid even with ties.
  assert recall==len(truth & set(jobs[j]))/10
  recalls.append(recall)
 # Validator must reject result corruption and assignment to the wrong query.
 bad=copy.deepcopy(rows);next(x for x in bad if x['event']=='result')['topk'][0][0]+=1
 for mutated,ref in [(bad,refs),(rows,[{i:all_scores[1-j][i] for i in row} for j,row in enumerate(jobs)])]:
  try:audit(mutated,jobs,128,1,reference_scores=ref)
  except AssertionError:negative+=1
  else:raise AssertionError('invalid reranking accepted')
 if nprobe==1:
  faulty=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=180,env=dict(env,HAVEN_PAYLOAD_FAULT='wrong_page'))
  (out/'wrong-page.stdout').write_text(faulty.stdout);(out/'wrong-page.stderr').write_text(faulty.stderr)
  assert faulty.returncode==0,faulty.stderr
  try:audit([json.loads(l) for l in faulty.stdout.splitlines()],jobs,128,1,reference_scores=refs)
  except AssertionError:negative+=1
  else:raise AssertionError('wrong-page candidate data accepted')
 cases.append(dict(nprobe=nprobe,candidates=32,recall_at_10=recalls,exact_within_candidates=True,bounded_stream_matches_batch=True,peak_frames_per_job=peak,stage_link_cases=link_cases))
# Paper metric boundary: top-100 and actual multi-pass native candidate sets.
# Probe all lists to guarantee candidate availability; this is not paper tuning.
top100_cases=[]
(out/'ground-truth-top100.json').write_text(json.dumps([sorted([score,i] for i,score in row.items())[:100] for row in all_scores])+'\n')
for candidate_count in [128,512]:
 restored.nprobe=16
 distances,ids=restored.search(queries.astype('float32'),candidate_count)
 jobs=ids.tolist();assert all(len(set(row))==candidate_count and min(row)>=0 for row in jobs)
 refs=[{i:all_scores[j][i] for i in row} for j,row in enumerate(jobs)]
 raw=''.join(' '.join(map(str,row))+'\n' for row in jobs)
 stem=f'top100-candidates-{candidate_count}'
 (out/(stem+'.input')).write_text(raw)
 (out/(stem+'-pq.json')).write_text(json.dumps(dict(ids=jobs,approximate_distances=distances.tolist()))+'\n')
 env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')}
 env.update(HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS='47')
 args=[exe,'2','4','mac32-stream-frames2-v1','u8-128',str(data),str(query),'--per-job-queries']
 r=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=180,env=env)
 (out/(stem+'.stdout')).write_text(r.stdout);(out/(stem+'.stderr')).write_text(r.stderr)
 (out/(stem+'.status.json')).write_text(json.dumps(dict(exit_code=r.returncode))+'\n');assert r.returncode==0,r.stderr
 rows=list(map(json.loads,r.stdout.splitlines()))
 profile=dict(stage_link_model='packed-v1',stage_link_gbps=47)
 audit_frames(rows,jobs,128,1,reference_scores=refs,**profile)
 results={x['job']:x['topk'] for x in rows if x['event']=='result'}
 recalls={10:[],100:[]}
 for j in range(2):
  assert len(results[j])==100
  expected=sorted([all_scores[j][i],i] for i in jobs[j])[:100]
  assert results[j]==expected
  for k in [10,100]:
   truth={i for score,i in sorted((score,i) for i,score in all_scores[j].items())[:k]}
   value=len(truth & {i for score,i in results[j][:k]})/k
   assert value==len(truth & set(jobs[j]))/k
   recalls[k].append(value)
 for change in ['truncate','score','query']:
  bad=copy.deepcopy(rows);target=next(x for x in bad if x['event']=='result')
  wrong=refs
  if change=='truncate':target['topk']=target['topk'][:10]
  elif change=='score':target['topk'][-1][0]+=1
  else:wrong=[{i:all_scores[1-j][i] for i in row} for j,row in enumerate(jobs)]
  try:audit_frames(bad,jobs,128,1,reference_scores=wrong,**profile)
  except AssertionError:negative+=1
  else:raise AssertionError('invalid native top100 accepted')
 durations=[x['end']-x['start'] for x in rows if x['event']=='reserve' and x['stage']=='sort']
 assert durations==([36000]*2 if candidate_count==128 else [108000]*2)
 top100_cases.append(dict(nprobe=16,candidates=candidate_count,returned_k=100,recall_at_10=recalls[10],recall_at_100=recalls[100],sort_durations_ps=durations,full_pipeline_audit=True))
manifest=dict(faiss=faiss.__version__,numpy=np.__version__,python=platform.python_version(),training_rows=16384,index_rows=1024,queries=2,dimension=128,nlist=16,pq_subquantizers=16,pq_bits=8,pq_bytes=16,threads=1,synthetic=True,training_query_streams_separate=True,equal_distance_pairs_possible=True,duplicate_distance_counts=[1024-len(set(row.values())) for row in all_scores])
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
report=dict(valid=True,cases=cases,top100_cases=top100_cases,negative_checks=negative,flat_ground_truth_verified=True,serialized_index_search_identical=True,gpu_execution=False,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
