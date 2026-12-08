"""Remote CPU metadata/query-content only. No GT, candidates, or quality reads."""
import socket,json,hashlib,os,struct
from pathlib import Path
import numpy as np
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main():
 assert socket.gethostname()=='kexin-server'
 old=R/'resident6/training1917_membership_v1/manifest.json';m=json.loads(old.read_text());assert m['complete'] and m['train_queries']==1917
 oldhash=sha(old);src=sha(Path(__file__));qp=B/'query.bin';qh=sha(qp)
 with qp.open('rb') as f:
  assert struct.unpack('<II',f.read(8))==(10000,128);q=np.frombuffer(f.read(),'u1').reshape(10000,128).copy()
 trainold=np.asarray(m['train_query_ids'],'i8');assert len(trainold)==1917 and np.all(np.diff(trainold)>0) and ah(trainold)==m['train_query_ids_i64_sha256'] and ah(q[trainold])==m['train_query_bytes_sha256']
 # Floor-spaced384 positions cover sorted1917; everythird goes tocalibration.
 ix=np.arange(384,dtype='i8')*1917//384;selected=trainold[ix]
 train=selected[np.arange(384)%3!=2];cal=selected[np.arange(384)%3==2]
 assert len(train)==256 and len(cal)==128 and not set(train)&set(cal)
 prior=set(range(2000))|set(map(int,m['consumed_confirmation_ids']));assert len(prior)==3152
 remaining=np.asarray(sorted(set(range(10000))-prior),'i8');assert len(remaining)==6848
 seen={q[i].tobytes() for i in prior};excluded=[];test=[];rng=np.random.default_rng(20261201)
 for i in rng.permutation(remaining):
  value=q[int(i)].tobytes()
  if value in seen:excluded.append(int(i));continue
  seen.add(value);test.append(int(i))
  if len(test)==512:break
 assert len(test)==512
 groups=[train.tolist(),cal.tolist(),test]
 assert len(set(sum(groups,[])))==896 and len({q[i].tobytes() for ids in groups for i in ids})==896
 D=R/'resident6/adaptive_policy_membership_v1';assert not D.exists();D.mkdir()
 result=dict(complete=True,source_sha256=src,parent_membership=str(old),parent_membership_sha256=oldhash,query_file=str(qp),query_sha256=qh,selection='floor-spaced384 sorted1917 rows; indexmod3!=2 train256,==2 cal128; RNG20261201 permutation6848 complement, first512 contentunique excludingall3152',test_seed=20261201,train_ids=groups[0],calibration_ids=groups[1],test_ids=groups[2],test_content_exclusions=excluded,cohort_content_sha256={k:ah(q[ids]) for k,ids in zip(('train','calibration','test'),groups)},cohort_ids_i64_sha256={k:ah(np.asarray(ids,'i8')) for k,ids in zip(('train','calibration','test'),groups)},historical_exposure='ALL public10000 previously queried for otherbenchmarkquality. Test is newly frozen and disjoint from this policy training/calibration and current3152, NOT historically pristine.',quality_or_gt_read=False,source_root='same original SIFT1B publicquery source; no newlearn query substitution',remaining_unselected_not_authorized_for_policy_tuning=True)
 assert sha(old)==oldhash and sha(qp)==qh and sha(Path(__file__))==src
 with (D/'manifest.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
 print(json.dumps(dict(path=str(D/'manifest.json'),sha256=sha(D/'manifest.json'),train=256,calibration=128,test=512,content_exclusions=len(excluded),query_sha256=qh),indent=2))
if __name__=='__main__':main()
