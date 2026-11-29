"""Packed-vector page gathering. Functional host-rerank adapter, not HAVEN NSP timing."""
import struct, math
PAGE=4096

def plan(ids, count, dim, dtype):
 if type(count) is not int or count<=0 or type(dim) is not int or dim<=0 or dtype not in ('u8','f32'):
  raise ValueError('invalid layout')
 width=dim*(1 if dtype=='u8' else 4)
 if not ids or len(set(ids))!=len(ids):raise ValueError('empty/duplicate candidates')
 spans={};pages=set()
 for i in ids:
  if type(i) is not int or not 0<=i<count:raise ValueError('candidate outside database')
  start=i*width;end=start+width;parts=[]
  while start<end:
   p=start//PAGE;n=min(end-start,PAGE-start%PAGE)
   parts.append((p,start%PAGE,n));pages.add(p);start+=n
  spans[i]=parts
 return sorted(pages),spans

def score_candidates(query, ids, count, dim, dtype, fetched):
 if any(not math.isfinite(x) for x in query):raise ValueError('nonfinite query')
 if len(query)!=dim:raise ValueError('invalid query')
 pages,spans=plan(ids,count,dim,dtype)
 if set(fetched)!=set(pages) or any(len(v)!=PAGE for v in fetched.values()):raise ValueError('missing/extra/truncated page')
 scores=[]
 for i in ids:
  raw=b''.join(fetched[p][o:o+n] for p,o,n in spans[i])
  values=raw if dtype=='u8' else struct.unpack('<'+'f'*dim,raw)
  score=sum((a-b)**2 for a,b in zip(query,values))
  if not math.isfinite(score):raise ValueError('nonfinite distance')
  scores.append((score,i))
 return scores

def rerank(query, ids, count, dim, dtype, fetched, k):
 if type(k) is not int or not 1<=k<=len(ids):raise ValueError('invalid k')
 return sorted(score_candidates(query,ids,count,dim,dtype,fetched))[:k]
