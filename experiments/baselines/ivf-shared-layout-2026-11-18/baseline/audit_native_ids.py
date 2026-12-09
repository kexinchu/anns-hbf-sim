"""Offline native-output comparison, on cloudsys01 only; not query timing."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
from pathlib import Path
import numpy as np,json,csv,hashlib
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18');out=r/'native_ids_audit'
basepath=Path('/home/kec23008/GC-ANNS/datasets/deep10m/base.10M.fbin')
n,d=np.fromfile(basepath,dtype='<u4',count=2);x=np.memmap(basepath,dtype='<f4',offset=8,mode='r',shape=(int(n),int(d)))
qpath=r/'rabitq_inputs/validation.fbin';nq,qd=np.fromfile(qpath,dtype='<u4',count=2);q=np.memmap(qpath,dtype='<f4',offset=8,mode='r',shape=(int(nq),int(qd))).astype(np.float64)
gt=np.load(r/'data/validation_gt.npz')['ids'][:,:10]
def distance(qi,ids):return np.square(x[np.asarray(ids,dtype=np.int64)].astype(np.float64)-q[qi]).sum(1)
gtd=np.array([distance(i,row) for i,row in enumerate(gt)]);threshold=gtd.max(1)
outputs={};report={'host':socket.gethostname(),'metric':'squared L2 FP64 offline','runs':{},'pairs':{},'distance_tolerance_for_near_ties':'rtol1e-6 atol1e-9; exact ties separately recorded','limitations':'Non-tie output changes exclude pure exact-ID ties but do not alone prove bound violation vs FP32 arithmetic. Source audit identifies asynchronous threshold changes and no query RNG.'}
for name in ['qd16a','qd16b','qd64']:
 path=out/(name+'_p32_r0.u64bin');shape=np.fromfile(path,dtype='<u8',count=2);ids=np.fromfile(path,dtype='<u8',offset=16).reshape(tuple(shape));assert ids.shape==gt.shape and ids.max()<n
 ds=np.array([distance(i,row) for i,row in enumerate(ids)])
 strict=np.array([len(set(map(int,row))&set(map(int,g)))/10 for row,g in zip(ids,gt)])
 tie=(ds<=threshold[:,None]).sum(1)/10
 csvrow=list(csv.DictReader((out/(name+'.csv')).open()))[-1]
 report['runs'][name]={'strict_recall':float(strict.mean()),'fp64_threshold_recall':float(tie.mean()),'native_recall':float(csvrow['recall_at_topk']),'pages':float(csvrow['io_pages_mean']),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 outputs[name]=(ids,ds,strict,tie)
for left,right in [('qd16a','qd16b'),('qd16a','qd64'),('qd16b','qd64')]:
 a,ad,ar,at=outputs[left];b,bd,br,bt=outputs[right];records=[]
 for qi in range(len(a)):
  sa,sb=set(map(int,a[qi])),set(map(int,b[qi]));removed=sorted(sa-sb);added=sorted(sb-sa)
  if not removed and not added:continue
  da=distance(qi,removed);db=distance(qi,added);ea=np.sort(da);eb=np.sort(db)
  exact=bool(np.array_equal(ea,eb));near=bool(np.allclose(ea,eb,rtol=1e-6,atol=1e-9))
  records.append({'qid':qi,'removed':removed,'added':added,'removed_fp64':da.tolist(),'added_fp64':db.tolist(),'exact_distance_tie':exact,'near_tie':near,'max_abs_replacement_gap':float(np.max(np.abs(ea-eb))),'left_strict':float(ar[qi]),'right_strict':float(br[qi]),'left_fp64_recall':float(at[qi]),'right_fp64_recall':float(bt[qi]),'gt_threshold':float(threshold[qi])})
 report['pairs'][left+'__'+right]={'different_id_sets':len(records),'exact_tie_only_queries':sum(z['exact_distance_tie'] for z in records),'near_tie_only_queries':sum(z['near_tie'] for z in records),'non_near_tie_queries':sum(not z['near_tie'] for z in records),'changed_fp64_recall_queries':int(np.sum(at!=bt)),'details':records}
(out/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps({**report,'pairs':{k:{x:y for x,y in v.items() if x!='details'} for k,v in report['pairs'].items()}},indent=2))
