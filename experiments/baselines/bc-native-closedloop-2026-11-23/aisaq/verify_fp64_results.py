#!/usr/bin/env python3
"""Offline audit of native result IDs/distances against original FP32 vectors in FP64."""
import argparse,array,csv,hashlib,json,math,mmap,struct,sys
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def matrix(p,code):
 with open(p,'rb') as f:n,d=struct.unpack('<II',f.read(8));v=array.array(code);v.frombytes(f.read())
 if sys.byteorder!='little':v.byteswap()
 assert len(v)==n*d,(p,n,d,len(v));return n,d,v
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for key in ['base','queries','ids','distances','output']:ap.add_argument('--'+key,type=Path,required=True)
 ap.add_argument('--truth',type=Path);ap.add_argument('--atol',type=float,default=0.0);ap.add_argument('--rtol',type=float,default=0.0);ap.add_argument('--max-errors',type=int,default=100)
 a=ap.parse_args();assert a.atol>=0 and a.rtol>=0 and not a.output.exists();a.output.mkdir(parents=True)
 inputs={k:{'path':str(getattr(a,k)),'sha256':sha(getattr(a,k))} for k in ['base','queries','ids','distances']}
 if a.truth:inputs['truth']={'path':str(a.truth),'sha256':sha(a.truth)}
 nq,d,queries=matrix(a.queries,'f');ni,k,ids=matrix(a.ids,'I');nd,kd,distances=matrix(a.distances,'f');assert nq==ni==nd and k==kd
 truth=None
 if a.truth:
  with a.truth.open('rb') as f:
   nt,kt=struct.unpack('<II',f.read(8));truth=array.array('I');truth.frombytes(f.read(nt*kt*4))
  if sys.byteorder!='little':truth.byteswap()
  assert nt==nq and kt>=k
 errors=[];error_count=0;perquery=[];exact_matches=0;max_abs=0.;max_rel=0.;all_integer=True
 def fail(record):
  nonlocal error_count
  error_count+=1
  if len(errors)<a.max_errors:errors.append(record)
 with a.base.open('rb') as f:
  nb,db=struct.unpack('<II',f.read(8));assert db==d and a.base.stat().st_size==8+nb*d*4
  mapped=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
  unique_ids=sorted(set(ids));assert all(0<=x<nb for x in unique_ids),'Out-of-range native ID'
  # Original corpus vectors, never PQ reconstructions or ground-truth distances.
  vectors={idx:struct.unpack_from('<'+str(d)+'f',mapped,8+idx*d*4) for idx in unique_ids}
  mapped.close()
 for row in range(nq):
  query=queries[row*d:(row+1)*d];chosen=ids[row*k:(row+1)*k];native=distances[row*k:(row+1)*k]
  if len(set(chosen))!=k:fail({'query_row':row,'error':'duplicate_result_ids'})
  row_abs=0.;row_rel=0.;row_bad=0
  for rank,(idx,got) in enumerate(zip(chosen,native)):
   vec=vectors[idx]
   expected=math.fsum((float(x)-float(y))**2 for x,y in zip(query,vec))
   all_integer=all_integer and all(float(x).is_integer() for x in query) and all(float(y).is_integer() for y in vec)
   abs_error=abs(float(got)-expected);rel_error=abs_error/max(abs(expected),1e-300)
   row_abs=max(row_abs,abs_error);row_rel=max(row_rel,rel_error);max_abs=max(max_abs,abs_error);max_rel=max(max_rel,rel_error)
   if got==expected:exact_matches+=1
   if not math.isfinite(got) or not math.isfinite(expected) or abs_error>a.atol+a.rtol*abs(expected):
    row_bad+=1;fail({'query_row':row,'rank':rank,'vector_id':idx,'native_distance':float(got),'fp64_squared_l2':expected,'absolute_error':abs_error,'relative_error':rel_error})
   if rank and native[rank]<native[rank-1]-(a.atol+a.rtol*abs(native[rank-1])):fail({'query_row':row,'rank':rank,'error':'distances_not_nondecreasing'})
  recall=len(set(chosen).intersection(truth[row*kt:row*kt+k]))/k if truth is not None else None
  perquery.append({'query_row':row,'max_absolute_error':row_abs,'max_relative_error':row_rel,'distance_mismatch_count':row_bad,'recall_at_k_strict':recall})
 with (a.output/'per_query.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(perquery[0]));w.writeheader();w.writerows(perquery)
 report={'complete':error_count==0,'queries':nq,'k':k,'dimension':d,'base_vectors':nb,'unique_returned_vectors':len(unique_ids),'distances_checked':nq*k,'exact_fp64_matches':exact_matches,'max_absolute_error':max_abs,'max_relative_error':max_rel,'atol':a.atol,'rtol':a.rtol,'all_checked_components_integer_valued':all_integer,'error_count':error_count,'errors_first_n':errors,
  'strict_recall_at_k':sum(x['recall_at_k_strict'] for x in perquery)/nq if truth is not None else None,'inputs':inputs,'analysis_sha256':sha(__file__),
  'scope':'Offline correctness audit only, no serving-time/RSS claim. Recompute squared L2 in FP64 from original FP32 base/query vectors using returned original IDs. Default exact equality is appropriate for this integer-valued SIFT FP32 dataset; other datasets require explicit numerical tolerance. Correct returned distances do not imply exact nearest-neighbor retrieval; strict common truth recall is separate.'}
 (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return 0 if not error_count else 1
if __name__=='__main__':sys.exit(main())
