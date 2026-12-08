"""Remote CPU-only strict GT/source/split validator for experiment consumers."""
import argparse,hashlib,json,socket
from pathlib import Path
assert socket.gethostname().split('.')[0] in ('cloudsys01','cloudsys02','kexin-server'),'REMOTE ONLY'
import numpy as np
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser();p.add_argument('--gt-dir',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--query',type=Path,required=True);p.add_argument('--split',choices=['training','calibration','test'],required=True);p.add_argument('--query-start',type=int,required=True);p.add_argument('--query-count',type=int,required=True)
p.add_argument('--expected-rows',type=int,default=32000000)
a=p.parse_args();m=json.loads((a.gt_dir/'gt_manifest.json').read_text());assert m['complete'] and m['strict_id_gt']
i=m['identity'];assert i['N']==a.expected_rows and i['D']==512 and i['query_rows']==[0,8704]
assert i['query_sha256']=='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
splits={'training':[0,4096],'calibration':[4096,4608],'test':[4608,8704]};assert i['split']==splits
lo,hi=splits[a.split];assert a.query_count>0 and lo<=a.query_start<a.query_start+a.query_count<=hi
assert sha(a.base)==i['base_sha256'] and sha(a.query)==i['query_sha256']
assert sha(Path(i['dataset_manifest']))==i['dataset_manifest_sha256']
assert sha(a.gt_dir/'build_manifest.json')==m['build_manifest_sha256']
assert sha(a.gt_dir/'strict_gt_ids_8704.npy')==m['strict_gt_ids_sha256']
assert sha(a.gt_dir/'strict_gt_distances_8704.npy')==m['strict_gt_distances_sha256']
ids=np.load(a.gt_dir/'strict_gt_ids_8704.npy');d=np.load(a.gt_dir/'strict_gt_distances_8704.npy')
assert ids.shape==d.shape==(8704,10) and np.all((ids>=0)&(ids<i['N'])) and np.all(np.isfinite(d)) and np.all(d>=0)
assert all(len(np.unique(row))==10 for row in ids)
assert np.all(d[:,1:]>=d[:,:-1]);tied=d[:,1:]==d[:,:-1];assert np.all((ids[:,1:]>ids[:,:-1])[tied])
print(json.dumps(dict(passed=True,split=a.split,requested_rows=[a.query_start,a.query_start+a.query_count],gt_manifest_sha256=sha(a.gt_dir/'gt_manifest.json'),full_corpus_fp64_all_queries=m['full_corpus_fp64_all_queries'],limitation=m['limitation']),indent=2))
