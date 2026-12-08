#!/usr/bin/env python3
"""Timing-free independent state/quality audit of saved native execution events."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
from pathlib import Path
import json,hashlib,struct,collections
import numpy as np
R=Path(__file__).resolve().parent;E=R/'native_evidence/native_capture_20k'
def fbin(name):
 p=R/'maintenance_inputs'/name
 with p.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(p,dtype='<f4',offset=8,shape=(n,d))
x=fbin('sift_first150k.fbin');q=fbin('sift_query_first256.fbin')
events=[json.loads(z) for z in (E/'events.jsonl').read_text().splitlines()]
active={i:i for i in range(20000)};version=0;pending=None;counts=collections.Counter();quality=[];truths={};snapshots=[];violations=[]
for i,e in enumerate(events):
 assert e['seq']==i
 if i:assert e['monotonic_ns']>=events[i-1]['monotonic_ns']
 name=e['event'];counts[name]+=1
 if name in ['insert_begin','delete_begin','update_begin']:
  assert pending is None;assert e['dataset_version']==version
  lid=e['logical_id'];assert e['prior_train_row']==active.get(lid)
  if e['input_train_row'] is not None:assert e['input_vector_sha256']==hashlib.sha256(np.asarray(x[e['input_train_row']]).tobytes()).hexdigest()
  pending=e
 elif name in ['insert_ack','delete_ack','update_ack']:
  assert pending and name==pending['event'].replace('begin','ack')
  assert e['logical_id']==pending['logical_id'];lid=e['logical_id']
  if name=='delete_ack':del active[lid]
  else:active[lid]=e['input_train_row']
  version+=1;assert e['dataset_version']==version;pending=None
 elif name=='query_begin':
  assert not pending and e['dataset_version']==version
  pairs=np.array(sorted(active.items()),dtype='<i8');assert len(active)==e['active_count']
  assert hashlib.sha256(pairs.tobytes()).hexdigest()==e['active_id_row_sha256']
  if version not in truths:
   ids=pairs[:,0];b=np.asarray(x[pairs[:,1]],dtype=np.float64);qq=np.asarray(q[:32],dtype=np.float64)
   d=(b*b).sum(1)[None,:]+(qq*qq).sum(1)[:,None]-2*qq@b.T
   truths[version]=[ids[np.lexsort((ids,row))[:10]].tolist() for row in d]
 elif name=='query_end':
  assert e['dataset_version']==version
  exact=truths[version][e['query_row']]
  if exact!=e['exact_current_ids']:violations.append({'query_row':e['query_row'],'version':version,'type':'exact_truth_float64_disagreement'})
  assert not set(e['returned_ids'])-active.keys()
  recall=len(set(e['returned_ids'])&set(exact))/10
  assert abs(recall-e['recall10'])<1e-10
  quality.append(recall)
 elif name=='snapshot':snapshots.append(e)
assert pending is None
result={'verified':not violations,'event_counts':dict(counts),'versions':version,'active_count':len(active),'unique_evaluated_versions':len(truths),'queries':len(quality),'mean_recall10_fp64_truth':float(np.mean(quality)),'ground_truth_disagreements':violations,'peak_rss_kib_at_snapshots':max(s['peak_rss_kib'] for s in snapshots),'initial_to_flushed_proc_io_delta':{k:snapshots[-1]['proc_io'][k]-snapshots[0]['proc_io'][k] for k in snapshots[0]['proc_io']},'snapshot_file_totals':{s['label']:sum(f['bytes'] for f in s['files']) for s in snapshots},'archive_sha256':hashlib.sha256((R/'native_capture_20k.tar.gz').read_bytes()).hexdigest(),'limitations':'proc IO includes logging/background work and is not per-record copy accounting, direct-media traffic, or NAND GC; wrapper version is not engine MVCC'}
(R/'NATIVE_MAINTENANCE_AUDIT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
assert not violations
