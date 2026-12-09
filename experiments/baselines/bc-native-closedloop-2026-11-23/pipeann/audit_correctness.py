#!/usr/bin/env python3
"""Independent output/event audit; CPU only, no model or native timing."""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
def fbin(path):
 with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
base=fbin(a.root/'data/base.fbin');queries=fbin(a.root/'data/profile.fbin')
with (a.root/'data/profile.truth').open('rb') as f:
 n,k=struct.unpack('<II',f.read(8));truth=np.fromfile(f,dtype='<u4',count=n*k).reshape(n,k)
reports={};results={}
for path in sorted((a.root/'pipeann/correctness').glob('*.L100.jsonl')):
 rows=[json.loads(l) for l in path.read_text().splitlines()]
 assert 0<len(rows)<=len(queries)
 reports[path.name]={'queries':len(rows),'rows_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 recall=[];maxerr=0;events_total=0;depths=[]
 for i,row in enumerate(rows):
  assert row['query_row']==i and len(row['ids'])==len(set(row['ids']))==10
  ids=np.array(row['ids'],dtype='i8');assert np.all((ids>=0)&(ids<len(base)))
  delta=base[ids].astype('f8')-queries[i].astype('f8')
  exact=np.sum(delta*delta,axis=1)
  observed=np.array(row['distances'],dtype='f8')
  err=float(np.max(np.abs(exact-observed)));maxerr=max(maxerr,err)
  assert np.array_equal(exact,observed),(path.name,i,err)
  recall.append(len(set(row['ids'])&set(truth[i,:10].tolist()))/10)
  if row['events']:
   born={};issued={};completed=set();expanded=set();peak=0;pending=set();last=0;bytecount=0
   for us,kind,node,parent,depth,offset,length in row['events']:
    assert us>=last;last=us
    if kind in [0,1]:
     assert node not in born
     if kind==0:assert parent==4294967295 and depth==0
     else:assert parent in expanded and depth==born[parent][1]+1
     born[node]=(parent,depth)
    else:
     assert born[node]==(parent,depth)
     if kind==2:
      assert node not in issued and offset%4096==0 and length%4096==0
      issued[node]=(offset,length);pending.add(node);peak=max(peak,len(pending));bytecount+=length
     elif kind==3:
      assert node in pending and issued[node]==(offset,length)
      pending.remove(node);completed.add(node)
     elif kind==4:
      assert node in completed and node not in expanded
      expanded.add(node)
     else:raise AssertionError(kind)
   assert not pending and len(issued)==row['request_count']==row['completed_observed']
   assert bytecount==row['requested_bytes']==row['completed_bytes']
   assert len(expanded)==row['expanded_nodes'] and peak==row['max_inflight']
   assert set(row['ids'])<=expanded
   depths.append(max(born[node][1] for node in issued))
   events_total+=len(row['events'])
 reports[path.name].update(recall_at_10=float(np.mean(recall)),max_fp64_distance_error=maxerr,
   validated_event_count=events_total,issued_discovery_depths=depths)
 results[path.name]=[r['ids'] for r in rows]
pairs=[]
for left,right in [('pair_timing.L100.jsonl','pair_instrumented.L100.jsonl')]:
 if left in results and right in results:
  assert len(results[left])==len(results[right])
  pairs.append({'left':left,'right':right,'queries':len(results[left]),
    'ordered_top10_equal':sum(x==y for x,y in zip(results[left],results[right]))})
out={'complete':True,'cases':reports,'paired_output_checks':pairs,
 'scope':'All returned distances independently recomputed by direct FP64 differences. Graph birth/issue/completion-observation/expansion trace audited; this is not physical service timing or global critical-path proof. HDD profiles are correctness-only.',
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(a.root/'pipeann/CORRECTNESS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
