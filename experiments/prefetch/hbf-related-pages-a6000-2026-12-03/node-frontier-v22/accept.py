import json,hashlib,tarfile
from pathlib import Path
import numpy as np
def digest(f):
 h=hashlib.sha256()
 with f.open('rb') as z:
  for b in iter(lambda:z.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
p=Path('.');cls=json.load(open('classification.json'));tim=json.load(open('timing_analysis.json'));assert cls['replay_answers_validated']==10000
rows=list(map(json.loads,open('replayed_answers.jsonl')));assert sorted(x['query'] for x in rows)==list(range(10000))
for line in open('guard.jsonl'):assert not json.loads(line)['foreign']
for B in [1,8]:
 r=json.load(open(f'resources-b{B}-r0-p0.json'));assert len(r['queries'])==32;assert sorted(q['query'] for q in r['queries'])==list(range(5000,5032));assert tim[str(B)]['validated_queries']==32
pr=np.load('predictions.npz');assert np.array_equal(pr['plus_graph'],pr['plus_partial_rank'])
info={'status':'PASS','full_10k_exact_replayed_queries':10000,'replayed_fresh_next_expanded_nodes':cls['all_fresh_next_expanded'],'train':[0,4000],'calibration':[4000,5000],'validation':[5000,10000],'timed_validation_queries_per_B':32,'resource_audited_query_executions':64,'physical_ledgers':36,'graph_ablation_same_validation_selections':True,'no_future_feature_inputs':'Only explicit selected indexes; future next parents, future pages and issue timestamps are labels/evaluation metadata','GPU_guard_foreign_processes':0,'new_ANN_ground_truth_available':False,'new_prefetch_performance_measured':False,'partial_rank_and_predictor_GPU_cost_measured':False,'time_windows':'baseline opportunity upper bounds, not latency savings'}
Path('ACCEPTANCE.json').write_text(json.dumps(info,indent=2))
files=[]
for f in p.iterdir():
 if not f.is_file() or f.is_symlink() or f.name in ['MANIFEST.json','accept.log']:continue
 if f.suffix in ['.py','.cpp','.cu','.cuh','.h','.sh','.md','.json','.jsonl','.log','.cfg','.txt','.joblib'] or f.name in ['features_extended.npy','timed_features.npy','predictions.npz','graph_incoming.npy']:files.append(f)
for f in Path('initial-outgoing-graph').iterdir():
 if f.is_file():files.append(f)
manifest={str(f):{'bytes':f.stat().st_size,'sha256':digest(f)} for f in files}
Path('MANIFEST.json').write_text(json.dumps(manifest,indent=2));files.append(Path('MANIFEST.json'))
with tarfile.open('/tmp/hbf-node-frontier-v22-results.tgz','w:gz',compresslevel=1) as t:
 for f in sorted(files):t.add(f,arcname=str(f))
a=Path('/tmp/hbf-node-frontier-v22-results.tgz');print('ARCHIVE',a.stat().st_size,digest(a),flush=True)
