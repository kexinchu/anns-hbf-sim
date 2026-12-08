"""Independent matrix-column checksum oracle and raw-clock validation."""
import pathlib,json,sys,hashlib,copy,statistics
import numpy as np

def audit(row):
 n=row['target_sectors'];m=row['noise_sectors'];order=np.random.default_rng(row['seed']+n).permutation(n)
 target=(order.reshape(-1,32)+1).sum(axis=0,dtype='uint64');noise=np.full(32,m//32,dtype='uint64');expected=np.concatenate([target,target,target,noise]);digest=hashlib.sha256(expected.tobytes()).hexdigest()
 if len(row['samples'])!=7:raise ValueError('missing repeat')
 for s in row['samples']:
  raw=s['raw']
  if len(raw)!=9 or any(raw[i]<=0 for i in [0,2,4,6,7]) or any(raw[i]<0 for i in [1,3,5]):raise ValueError('invalid clock')
  if s['checksum_sha256']!=digest or s['expected_sha256']!=digest:raise ValueError('matrix oracle mismatch')
  for field,i in [('prime_ns',0),('first_reload_ns',2),('hot_ns',4)]:
   if abs(s[field]-raw[i]*raw[7]/raw[6])>1e-6:raise ValueError('clock conversion changed')
 return True
if __name__=='__main__':
 root=pathlib.Path(sys.argv[1]);spec=json.loads(pathlib.Path(sys.argv[2]).read_text())['first_reload_protocol'];rows=[json.loads(s) for s in (root/'samples.jsonl').read_text().splitlines()];keys=[(r['seed'],r['target_sectors'],r['noise_sectors'],r['policy']) for r in rows];expected={(s,n,m,p) for s in spec['seeds'] for n in spec['target_sectors'] for m in spec['noise_sectors'] for p in spec['policies']};assert set(keys)==expected and len(keys)==len(set(keys))
 for r in rows:audit(r)
 variants=[]
 for field in ['checksum_sha256','expected_sha256']:
  bad=copy.deepcopy(rows[0]);bad['samples'][0][field]='0'*64;variants.append(bad)
 bad=copy.deepcopy(rows[0]);bad['samples'][0]['raw'][6]=0;variants.append(bad)
 bad=copy.deepcopy(rows[0]);bad['samples'][0]['first_reload_ns']+=1;variants.append(bad)
 bad=copy.deepcopy(rows[0]);bad['samples'].pop();variants.append(bad)
 for bad in variants:
  try:audit(bad)
  except ValueError:pass
  else:raise AssertionError('negative accepted')
 groups=[]
 for n in spec['target_sectors']:
  for p in spec['policies']:
   for m in spec['noise_sectors']:
    samples=[s for r in rows if (r['target_sectors'],r['noise_sectors'],r['policy'])==(n,m,p) for s in r['samples']]
    groups.append(dict(target_sectors=n,noise_sectors=m,policy=p,first_reload_ns=statistics.median(s['first_reload_ns'] for s in samples),hot_ns=statistics.median(s['hot_ns'] for s in samples)))
 result=dict(independent_checksum_oracle=True,cases=len(rows),negative_mutations_rejected=len(variants),hardware_accepted=False,groups=groups);(root/'audit.json').write_text(json.dumps(result,indent=2));print('PASS',len(rows),'cases;',len(variants),'negatives')
