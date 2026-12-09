"""Post-run independent result oracle. No fitting or model updates.
Computes chain endpoint using inverse cycle rank +256, not iterative loads.
"""
import pathlib,sys,json,hashlib,statistics,collections,copy
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from resource_probe_analysis import summarize
from resource_probe_v5 import cases

def audit_row(row):
 summarize(row);c=row['case'];n=c['nodes'];threads=c['warps']*32;ilp=c['ilp'];b=c['blocks'];noise=c['noise']
 perm=np.random.default_rng(row['seed']+n).permutation(n);rank=np.empty(n,dtype='int64');rank[perm]=np.arange(n)
 starts=((np.arange(threads)//32)[:,None]*ilp+np.arange(ilp)[None,:])*97%n
 endpoints=perm[(rank[starts]+256)%n].sum(axis=1,dtype='uint64')
 noise_sum=np.maximum(0,(noise*32-np.arange(threads)+threads-1)//threads).astype('uint64')
 arr=np.broadcast_to(np.stack([endpoints,endpoints,noise_sum]),(b,3,threads)).copy()
 digest=hashlib.sha256(arr.tobytes()).hexdigest()
 for s in row['samples']:
  if s['checksum_sha256']!=digest or s['expected_checksum_sha256']!=digest:raise ValueError('independent cycle-rank checksum mismatch')
 maxov=max(v['max_observed_cta_overlap'] for v in summarize(row)['overlap'])
 if c['shared']==66048 and maxov>1:raise ValueError('66KiB residency prediction failed')
 if c['shared']==32768 and maxov>3:raise ValueError('32KiB residency prediction failed')
 p1=[t[3]-t[2] for s in row['samples'] for t in s['trace']];p2=[t[6]-t[5] for s in row['samples'] for t in s['trace']]
 return dict(seed=row['seed'],**c,event_median_ns=statistics.median(s['event_ns'] for s in row['samples']),pass1_median_ns=statistics.median(p1),pass2_median_ns=statistics.median(p2),max_CTA_overlap=maxov,logical_warp_load_instructions_per_pass=c['warps']*ilp*256,actual_physical_requests=None)

def main():
 root=pathlib.Path(sys.argv[1]);protocol=json.loads(pathlib.Path(sys.argv[2]).read_text());run=json.loads((root/'run.json').read_text());status=json.loads((root/'status.json').read_text())
 assert status['complete'];assert run['protocol_sha256']==hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()
 rows=[json.loads(s) for s in (root/'samples.jsonl').read_text().splitlines()];sms=min(r['case']['blocks'] for r in rows if r['case']['kind']=='contention')
 key=lambda seed,c:(seed,json.dumps(c,sort_keys=True))
 expected={key(seed,c) for seed in protocol['seeds'][run['split']] for c in cases(protocol,sms)}
 actual=[key(r['seed'],r['case']) for r in rows];assert len(actual)==len(set(actual)) and set(actual)==expected,'missing/duplicate/unfrozen case'
 results=[audit_row(r) for r in rows]
 mutations=[]
 for field in ['checksum_sha256','expected_checksum_sha256']:
  r=copy.deepcopy(rows[0]);r['samples'][0][field]='0'*64;mutations.append(r)
 r=copy.deepcopy(rows[0]);r['samples'].pop();mutations.append(r)
 r=copy.deepcopy(rows[0]);r['samples'][0]['trace'][0][8]+=1;mutations.append(r)
 r=copy.deepcopy(rows[0]);r['attributes']['local_size_bytes']=4;mutations.append(r)
 for r in mutations:
  try:audit_row(r)
  except (ValueError,AssertionError):pass
  else:raise AssertionError('corrupted sample accepted')
 out=dict(independent_oracle='cycle-rank endpoint +256 and arithmetic interference sum',rows=len(rows),samples=len(rows)*9,checksum_comparisons=status['checksum_checks'],negative_mutations_rejected=len(mutations),physical_outstanding_limit=None,hardware_accepted=False,numerical_latency_gate='unsupported, not passed',groups=results)
 (root/'audit.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))
if __name__=='__main__':main()
