import numpy as np,json,collections,hashlib
from pathlib import Path
N=10000000;P=(N+2)//3
root=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
g=np.memmap(root/'graph.u32',dtype='<u4',mode='r',shape=(N,64));inv=np.memmap(root/'inverse.u32',dtype='<u4',mode='r');order=np.memmap(root/'order.u32',dtype='<u4',mode='r')
a=np.memmap('paths.bin',dtype='<u4',mode='r');pos=0
freq=np.zeros((2,P),np.int32);later=np.zeros((2,P),np.int32);age=collections.Counter();bestage=collections.Counter();rounds=[];sizes=[];parents_count=0;causal=0
trans=[collections.Counter(),collections.Counter()]; anchors=[collections.Counter(),collections.Counter()];examples=[];allwaves={};source_coverage=[];fresh_next=[]
seed=np.unique(inv[np.array([0,N//4,N//2,3*N//4])]//3)
while pos<len(a):
 qi,nw=map(int,a[pos:pos+2]);pos+=2;seen=np.zeros(P,bool);first=np.full(P,-1,np.int16);expanded=set();ws=[];aps=[]
 for r in range(nw):
  npg,npar=map(int,a[pos:pos+2]);pos+=2;ps=np.array(a[pos:pos+npg]);pos+=npg;pa=np.array(a[pos:pos+npar]);pos+=npar
  assert not seen[ps].any()
  if r==0: assert np.array_equal(ps,seed)
  else:
   assert all(int(x) not in expanded for x in pa);expanded.update(map(int,pa))
   pp=inv[pa]//3;assert seen[pp].all()
   dest=np.unique(inv[np.asarray(g[pa]).ravel()]//3);expected=dest[~seen[dest]]
   assert np.array_equal(ps,expected),(qi,r,len(ps),len(expected))
   if qi<10000:
    ages=r-first[pp];age.update(map(int,ages));parents_count+=len(pa)
    if len(pa):bestage[int(ages[0])]+=1;aps.append((r,int(pp[0])))
    fresh=pa[ages==1]
    if len(ps):
     fd=np.unique(inv[np.asarray(g[fresh]).ravel()]//3) if len(fresh) else np.array([],np.uint32)
     fresh_next.append((len(np.intersect1d(ps,fd,assume_unique=True)),len(ps)))
   causal+=1
  seen[ps]=True;first[ps]=r;ws.append((ps,pa))
  if qi<10000:
   half=int(qi>=5000);freq[half,ps]+=1
   if r>=2:later[half,ps]+=1
   sizes.append(len(ps))
 if qi<10000:
  rounds.append(nw)
  for (r,p),(s,q) in zip(aps,aps[1:]):
   if r>=2 and s==r+1:trans[half][(p,q)]+=1;anchors[half][p]+=1
  if qi in [0,1,5000]:examples.append({'query':qi,'waves':[{'round':r,'pages':len(ps),'first_page_ids':ps[:12].tolist(),'parents':len(pa),'best_parent':int(pa[0]) if len(pa) else None} for r,(ps,pa) in enumerate(ws)]})
 else:allwaves[qi-10000]=ws
 if qi%500==499:print('ANALYZED',qi+1,flush=True)
# independent old simulator regression, same answers and demand-page sets per wave
ans={x['query']:x for x in map(json.loads,open('answers.jsonl'))}
old=Path('/dev/shm/hbf-pressure-normal-first-v20-20261207/full-b1-r0-p0.jsonl')
rows=[x for x in map(json.loads,open(old)) if x.get('mode')==0]
print('OLD_KEYS',list(rows[0]) if rows else [],flush=True)
reg=[]
for x in rows:
 q=x['query'];assert ans[10000+q]['ids']==x['ids'];reg.append(q)
np.savez_compressed('page_frequency.npz',all=freq,after_prefix=later)
def distribution(x):return {'mean':float(np.mean(x)),'p50':float(np.percentile(x,50)),'p95':float(np.percentile(x,95)),'min':int(np.min(x)),'max':int(np.max(x))}
# diagnostic: train a next-anchor lookup, evaluate exclusively on held-out queries
rank={}
for (p,q),c in trans[0].items():rank.setdefault(p,[]).append((c,q))
for p in rank:rank[p].sort(key=lambda x:(-x[0],x[1]))
total=sum(trans[1].values());supported=hit1=hit4=0
for (p,q),c in trans[1].items():
 if anchors[0][p]>=20:
  supported+=c;pred=[z[1] for z in rank[p][:4]];hit1+=c*(q==pred[0]);hit4+=c*(q in pred)
pop=[]
for label,counts in [('all',freq),('after_first_two_waves',later)]:
 ix=np.argsort(-counts[0],kind='stable');totaltest=int(counts[1].sum())
 pop.append({'scope':label,'distinct_train_pages':int(np.count_nonzero(counts[0])),'distinct_test_pages':int(np.count_nonzero(counts[1])),'test_visits':totaltest,'test_visits_to_train_seen_pages':int(counts[1,counts[0]>0].sum()),'top_train_pages_test_coverage':{str(k):float(counts[1,ix[:k]].sum()/totaltest) for k in [10,100,1000,10000]},'top10':[{'page':int(p),'train':int(counts[0,p]),'test':int(counts[1,p])} for p in ix[:10]]})
res={'queries':10000,'causal_waves_validated_including_regression':causal,'regression_query_ids':reg,'rounds_including_seed_and_empty':distribution(rounds),'pages_per_wave':distribution(sizes),'pages_per_query':distribution([ans[q]['pages'] for q in range(10000)]),'expanded_parents':parents_count,'parent_page_age_histogram':dict(age),'best_parent_page_age_histogram':dict(bestage),'next_demand_pages_explained_by_just_read_parent_nodes':{'explained':sum(x for x,y in fresh_next),'total':sum(y for x,y in fresh_next)},'page_popularity':pop,'next_best_parent_page_diagnostic':{'test_transitions':total,'supported_with_train_source_count_ge20':supported,'hits_top1':hit1,'hits_top4':hit4,'train_distinct_pairs':len(trans[0]),'test_distinct_pairs':len(trans[1]),'test_transitions_seen_in_train':sum(c for pair,c in trans[1].items() if pair in trans[0])},'examples':examples}
Path('analysis.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)
