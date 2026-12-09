"""Remote CPU independent calibration-candidate audit; never quality eligibility."""
import argparse,json,pathlib,hashlib,socket
assert socket.gethostname().split('.')[0]=='cloudsys01'
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,required=True);p.add_argument('--pattern',default='candidates-rep0-q*.npz');p.add_argument('--split',choices=['calibration','test'],default='calibration');a=p.parse_args()
qlo,qhi=(4096,4608) if a.split=='calibration' else (4608,8704)
root=pathlib.Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');gpath=root/'gt32m_cuvs/strict_gt_ids_8704.npy'
assert hashlib.sha256(gpath.read_bytes()).hexdigest()=='06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599'
gt=np.load(gpath);base=np.memmap(root/'laion32m.fbin',mode='r',dtype='<f4',offset=8,shape=(32000000,512));query=np.memmap('/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin',mode='r',dtype='<f4',offset=8,shape=(10000,512))
identity=json.loads((a.run/'config.json').read_text()) if (a.run/'config.json').exists() else json.loads((a.run/'input_gate.json').read_text())
assert identity['base_sha256']=='a2a7136cd2995ea58d3ee18c1e8dbf379e7300e373f2ea4731bab297803d7b4b'
query_path=pathlib.Path('/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin')
assert hashlib.sha256(query_path.read_bytes()).hexdigest()=='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
if 'params' in identity:assert pathlib.Path(identity['params']['queries']).resolve()==query_path.resolve() and pathlib.Path(identity['params']['base']).resolve()==(root/'laion32m.fbin').resolve()
else:assert identity['query_sha256']=='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
files=sorted(a.run.glob(a.pattern));assert files,'No completed candidate batches';report=[]
for f in files:
 off=int(f.stem.rsplit('-q',1)[1]);z=np.load(f);ids=z['ids'];ans=z['answer'];assert qlo<=off<off+len(ids)<=qhi
 assert ids.ndim==2 and ans.shape==(len(ids),10) and np.all(ids>=0) and np.all((ans>=0)&(ans<32000000)) and np.all((ids<32000000)|((ids.dtype==np.uint32)&(ids==4294967295)))
 if np.any(ids==4294967295):
  raw=z['raw_ids'];approx=z['raw_approx'];assert np.all((raw<32000000)|((raw==4294967295)&(approx==np.finfo('f4').max)))
 cov=[];rec=[];scoreerr=None;disagree=0;set_disagree=0
 for i,row in enumerate(ids):
  valid=row<32000000;row=row[valid];assert len(row)>=10
  assert len(np.unique(row))==len(row) and len(np.unique(ans[i]))==10
  truth=set(map(int,gt[off+i]));cov.append(len(set(map(int,row))&truth)/10);rec.append(len(set(map(int,ans[i]))&truth)/10)
  delta=np.asarray(base[row],dtype='f8')-np.asarray(query[off+i],dtype='f8');dist=np.sum(delta*delta,axis=1);expected=row[np.lexsort((row,dist))[:10]];disagree+=int(not np.array_equal(expected,ans[i]));set_disagree+=int(set(map(int,expected))!=set(map(int,ans[i])))
  if 'exact' in z:scoreerr=max(0.0 if scoreerr is None else scoreerr,float(np.max(abs(dist-z['exact'][i][valid]))))
 report.append({'path':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'query_rows':[off,off+len(ids)],'candidate_count':ids.shape[1],'candidate_coverage':float(np.mean(cov)),'answer_recall':float(np.mean(rec)),'fp64_answer_order_or_set_disagreement_rows':disagree,'fp64_answer_set_disagreement_rows':set_disagree,'fp64_answer_order_only_disagreement_rows':disagree-set_disagree,'max_stored_fp32_score_error_vs_fp64':scoreerr})
out={'scope':'independent completed-batch '+a.split+' quality audit; no parameter tuning; does not qualify incomplete run','split':a.split,'reports':report,'gt_sha256':'06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599'};(a.run/'independent_candidate_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
