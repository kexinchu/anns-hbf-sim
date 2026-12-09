"""CPU provenance audit of already used query rows only. No GPU or raw vectors."""
from pathlib import Path
import json,hashlib,struct,socket
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'training1917_membership_v1';assert not D.exists()
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
paths=[O/'ordinary_serving_sample64_6_custom_v1/results.json',O/'gpu_full_resident_qualified16_6b_r50000.json',O/'native_confirmation/results.json',O/'confirmation.json']
inputs={str(p):sha(p) for p in paths};ordinary,qualified,conf,old=map(load,paths)
uniform=ordinary['config']['qids'];diagnostic=[r['qid'] for r in qualified['rows']];stress=[111,1793,1572];cap=[354]
excluded=set(uniform)|set(diagnostic)|set(stress)|set(cap);native_conf=set(conf['config']['query_ids']);old_conf={r['qid'] for r in old['queries']}
assert len(excluded)==83 and len(native_conf)==1024 and len(old_conf)==128 and not native_conf&old_conf
assert all(0<=q<2000 for q in excluded) and all(2000<=q<10000 for q in native_conf|old_conf)
query=Path('/data/bigann1b-gate/query.bin');st=query.stat();frozen=conf['config']['file_provenance']['queries']
assert str(query)==frozen['path'] and st.st_size==frozen['bytes'] and st.st_mtime_ns==frozen['mtime_ns']
known=set(range(2000))|native_conf|old_conf;rows={};digest=hashlib.sha256()
with query.open('rb') as f:
 assert struct.unpack('<II',f.read(8))==(10000,128)
 for q in sorted(known):
  f.seek(8+q*128);b=f.read(128);assert len(b)==128;rows[q]=b;digest.update(struct.pack('<I',q));digest.update(b)
blocked_content={rows[q] for q in excluded|native_conf|old_conf};seen=set();train=[];rejected=[]
for q in range(2000):
 if q in excluded:continue
 if rows[q] in blocked_content:rejected.append(dict(qid=q,reason='content_equal_excluded_eval_or_consumed_confirmation'));continue
 if rows[q] in seen:rejected.append(dict(qid=q,reason='content_equal_prior_training_row'));continue
 seen.add(rows[q]);train.append(q)
assert not set(train)&excluded and not set(train)&(native_conf|old_conf)
assert not seen&blocked_content
idsbytes=b''.join(struct.pack('<q',q) for q in train);trainbytes=b''.join(rows[q] for q in train)
result=dict(complete=True,scope='Only previously used validation2000 and consumed confirmation128+1024 content read. Remaining6848 unopened. No candidate generation, fitting or quality evaluation.',order='ascending original validation query ID; content exclusions only; no replacement',pre_content_candidates=1917,train_query_ids=train,train_queries=len(train),train_query_ids_i64_sha256=hashlib.sha256(idsbytes).hexdigest(),train_query_bytes_sha256=hashlib.sha256(trainbytes).hexdigest(),content_exclusions=rejected,excluded_validation_ids=sorted(excluded),uniform64=uniform,qualified16=diagnostic,stress=stress,cap=cap,consumed_confirmation_ids=sorted(native_conf|old_conf),known_rows_read=len(known),known_rows_qid_content_sha256=digest.hexdigest(),source_sha256=sha(Path(__file__)),inputs=inputs,query_provenance=dict(path=str(query),bytes=st.st_size,mtime_ns=st.st_mtime_ns,header=[10000,128]))
assert query.stat().st_size==st.st_size and query.stat().st_mtime_ns==st.st_mtime_ns
for p,h in inputs.items():assert sha(Path(p))==h
D.mkdir();(D/'manifest.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['train_query_ids','consumed_confirmation_ids','uniform64','qualified16','excluded_validation_ids']},indent=2))
