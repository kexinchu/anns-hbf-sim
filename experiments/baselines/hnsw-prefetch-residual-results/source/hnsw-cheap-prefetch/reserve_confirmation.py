"""Reserve remaining independent queries; never trace, score, or evaluate latency."""
from pathlib import Path
import socket,json,hashlib,datetime
import numpy as np
import h5py
host=socket.gethostname()
assert host.startswith(('cloudsys','kexin-server'))
R=Path(__file__).resolve().parent;D=R.parent/'hnsw-layout-generalization/data'
paths=[D/'train4096_query_ids.npy',D/'validation_query_ids.npy',D/'test_query_ids.npy',R.parent/'hnsw-layout-diagnosis/confirm_query_ids.npy',R.parent/'hnsw-prefetch/holdout_query_ids.npy',R/'prior_local_fresh_query_ids.npy',R/'fresh_query_ids.npy']
used=set(np.concatenate([np.load(p) for p in paths]).tolist())
with h5py.File(D/'sift-128-euclidean.hdf5','r') as f:q=np.asarray(f['test'],np.float32)
used_contents=set(map(bytes,q[sorted(used)]));seen=set();remaining=[];aliases=[]
for i in range(len(q)):
 if i in used:continue
 c=bytes(q[i])
 if c in used_contents or c in seen:aliases.append(i);continue
 remaining.append(i);seen.add(c)
ids=np.array(remaining,dtype=np.int64)
assert len(ids)==527,(len(ids),len(used),aliases)
assert len(seen)==len(ids) and not seen&used_contents
# Audit all preexisting materialized ID splits, rather than assuming only the named ones exist.
audit=[]
for p in sorted(R.parent.rglob('*query_ids.npy')):
 if p.name=='confirmation527_query_ids.npy':continue
 other=np.load(p);overlap=set(other.tolist())&set(ids.tolist())
 assert not overlap,(str(p),sorted(overlap))
 audit.append({'path':str(p),'count':int(other.size),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'overlap':0})
np.save(R/'confirmation527_query_ids.npy',ids)
np.save(R/'confirmation527_queries.npy',q[ids])
m={'host':host,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'queries':527,'used_unique_ids':len(used),'excluded_duplicate_contents':aliases,'internal_content_unique':True,'disjoint_from_all_used_contents':True,'query_ids_sha256':hashlib.sha256((R/'confirmation527_query_ids.npy').read_bytes()).hexdigest(),'queries_sha256':hashlib.sha256((R/'confirmation527_queries.npy').read_bytes()).hexdigest(),'prior_id_files_audited':audit,'latency_evaluated':False,'trace_or_score_generated':False,'selection_rule':'all remaining independent contents in ascending dataset ID; no outcome-based filtering','usage_restriction':'Do not evaluate candidate latency until validation-only mechanism/config freeze is persisted. Dataset final confirmation, not a tuning set.','evidence_scope':'No overlap with every existing materialized query-ID split. No prior latency use found in declared drivers; cannot prove absence of unrecorded execution.'}
(R/'confirmation527_reservation.json').write_text(json.dumps(m,indent=2))
print(json.dumps({k:v for k,v in m.items() if k!='prior_id_files_audited'},indent=2))
