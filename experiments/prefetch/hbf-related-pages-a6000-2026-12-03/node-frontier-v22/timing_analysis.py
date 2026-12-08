import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,joblib,collections,bisect,itertools
from pathlib import Path
N=10000000;P=3333334;src=Path('/dev/shm/hbf-page-paths-10k-v21-20261207');root=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
g=np.memmap(root/'graph.u32','<u4',mode='r',shape=(N,64));inv=np.memmap(root/'inverse.u32','<u4',mode='r');order=np.memmap(root/'order.u32','<u4',mode='r');x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));qs=np.memmap(src/'queries.f32',np.float32,mode='r',shape=(10176,200));raw=np.memmap(src/'paths.bin','<u4',mode='r');pos=0;tr={}
while pos<len(raw):
 qi,nw=map(int,raw[pos:pos+2]);pos+=2;ws=[]
 for r in range(nw):
  n,m=map(int,raw[pos:pos+2]);pos+=2;ps=raw[pos:pos+n];pos+=n;pa=raw[pos:pos+m];pos+=m
  if 5000<=qi<5032:ws.append((ps,pa))
 if ws:tr[qi]=ws
answers={d['query']:d['ids'] for d in map(json.loads,open(src/'answers.jsonl'))};models=joblib.load('models.joblib')
def score(ids,q):
 xx=np.asarray(x[ids]);v=np.zeros((len(ids),32),np.float32)
 for b in range(0,200,32):
  n=min(32,200-b);v[:,:n]+=xx[:,b:b+n]*q[b:b+n]
 for o in (16,8,4,2,1):v[:,:32-o]=v[:,:32-o]+v[:,o:]
 return v[:,0]
def dist(v):
 if not len(v):return None
 v=np.asarray(v)/1e6
 return {'n':len(v),'mean_us':float(v.mean()),'p10_us':float(np.percentile(v,10)),'p50_us':float(np.median(v)),'p90_us':float(np.percentile(v,90)),'fraction_ge_20us':float((v>=20).mean())}
allresults={};savedrows=[];allmeta=[]
for B in [1,8]:
 prefix=f'timed-b{B}';runs=list(map(json.loads,open(prefix+'.jsonl')))
 assert len(runs)==32
 for d in runs:assert d['ids']==answers[d['query']];assert d['recall'] is None
 audit=collections.defaultdict(dict)
 for d in map(json.loads,open(prefix+'-waves.jsonl')):
  if d['event']=='control':audit[d['query']][d['round']]=d['t_ps'];assert d['pages']==tr[d['query']][d['round']][0].tolist()
 batches=collections.defaultdict(lambda:collections.defaultdict(list));issues={};gates={};alltimes={};resourcechecks=[]
 for file in sorted(Path('.').glob(prefix+'-ledger-*.jsonl')):
  q0=int(file.name.split('-q')[1].split('-')[0]);events=list(map(json.loads,open(file)));pending=0;free=8192;openings=[]
  for t,group in itertools.groupby(events,key=lambda z:z['t_ps']):
   same=list(group)
   for e in same:
    ev=e['event'];s=e['slot'];q=q0+s
    if ev=='wave_known':pending+=e['value']
    elif ev=='read_issue':pending-=1;free-=1;issues[q,e['page']]=t
    elif ev=='score_done':free+=1
    assert 0<=free<=8192 and pending>=0
   if pending==0 and free>0:openings.append(t)
   scores=collections.defaultdict(list)
   for e in same:
    if e['event']=='score_done':scores[q0+e['slot']].append(e['page'])
   for q,ps in scores.items():batches[q][t]=ps
  assert free==8192 and pending==0;resourcechecks.append(file.name)
  for q in range(q0,q0+B):gates[q]=openings
 rows=[];meta=[];totalfresh=0;finalfresh=0;batchcounts=collections.Counter()
 for qi in range(5000,5032):
  ws=tr[qi];pagewave={int(p):r for r,(ps,pa) in enumerate(ws) for p in ps};groups=collections.defaultdict(list)
  for t,ps in sorted(batches[qi].items()):
   r=pagewave[ps[0]];assert all(pagewave[p]==r for p in ps);groups[r].append((t,ps))
  front=[];expanded=set();seen=set()
  for r,(ps,pa) in enumerate(ws):
   if r:
    expected=[i for s,i in front if i not in expanded][:64];assert expected==pa.tolist();expanded.update(expected)
   adj=np.asarray(g[pa]).ravel() if len(pa) else np.array([],np.uint32);incoming=collections.Counter(map(int,adj));page_incoming=collections.Counter(map(int,inv[adj]//3));bestlink={}
   for j,node in enumerate(adj):bestlink.setdefault(int(node),j//64+1)
   old=front.copy();old10=old[9][0] if len(old)>=10 else 0;old64=old[63][0] if len(old)>=64 else 0;oldun=sum(i not in expanded for s,i in old);seen_before=seen.copy();current=set(map(int,ps));seen.update(current);done=set();wavebest=(-float('inf'),-2**32);nextparents=set(map(int,ws[r+1][1])) if r+1<len(ws) else set();nextpages=set(map(int,ws[r+1][0])) if r+1<len(ws) else set()
   assert sorted(p for t,pp in groups[r] for p in pp)==ps.tolist()
   for bi,(t,pp) in enumerate(groups[r]):
    positions=(np.asarray(pp,np.int64)[:,None]*3+np.arange(3)).ravel();ids=np.asarray(order[positions[positions<N]]);ss=score(ids,qs[qi]);fresh=list(zip(map(float,ss),map(int,ids)));newids=set(map(int,ids));sortfresh=sorted(fresh,key=lambda v:(-v[0],v[1]));best=sortfresh[0];fire=(best[0],-best[1])>wavebest and best[0]>old10;wavebest=max(wavebest,(best[0],-best[1]));done.update(pp);remain=len(ps)-len(done);batchcounts['early' if remain else 'final']+=1
    front=sorted(front+fresh,key=lambda v:(-v[0],v[1]))[:128];eligible=[v for v in front if v[1] not in expanded][:64];brank={i:j+1 for j,(s,i) in enumerate(sortfresh)};pgbest={}
    for s,i in fresh:pg=int(inv[i]//3);pgbest[pg]=max(pgbest.get(pg,-float('inf')),s)
    for rank,(s,i) in enumerate(eligible,1):
     if i not in newids:continue
     label=i in nextparents;pg=int(inv[i]//3);dest=set(map(int,inv[np.asarray(g[i])]//3));novel=dest-seen
     row=[qi,r,bi,i,int(label),int(fire and i==best[1]),int(remain>0),rank,s,s-old10,s-old64,1+sum((-z[0],z[1])<(-s,i) for z in old),len(done)/len(ps),remain,len(novel),len(dest&seen_before),len(dest&current),len(dest),s-pgbest[pg],sum(int(inv[j]//3)==pg for v,j in front),brank[i],oldun,(len(ps)+1023)//1024,incoming[i],page_incoming[pg],bestlink.get(i,65)]
     if r>=2:
      totalfresh+=label;finalfresh+=label and remain==0
      rows.append(row);o=gates[qi];gi=bisect.bisect_left(o,t);gate=o[gi] if gi<len(o) else None
      meta.append({'B':B,'query':qi,'round':r,'node':i,'score_ready_ps':t,'next_control_ps':audit[qi].get(r+1),'baseline_admission_open_ps':gate,'novel_pages':sorted(novel),'next_hits':sorted(novel&nextpages),'hit_issue_ps':{str(p):issues[qi,p] for p in novel&nextpages}})
  assert [i for s,i in front[:10]]==answers[qi]
 a=np.asarray(rows,np.float32);y=a[:,4].astype(bool);early=a[:,6]>0
 assert int(y.sum())==totalfresh
 selections={'partial_top64':np.ones(len(a),bool),'partial_top8':a[:,7]<=8,'previous_fused_trigger':(a[:,5]>0)&(a[:,14]>0)}
 for name,bundle in models.items():selections[name]=bundle['model'].predict_proba(a[:,bundle['features']])[:,1]>=bundle['threshold']
 results={}
 for name,sel in selections.items():
  mask=sel&early&(a[:,14]>0);n=int(mask.sum());tp=int(y[mask].sum());lead=[];openlead=[];controllead=[];target={};proposal=set();perquery=collections.Counter();gate_after=0
  for idx in np.flatnonzero(mask):
   m=meta[idx];q=m['query'];r=m['round'];perquery[q]+=1;t=m['score_ready_ps'];gate=m['baseline_admission_open_ps']
   for p in m['novel_pages']:proposal.add((q,r,p))
   for p in m['next_hits']:
    key=(q,r,p);target[key]=min(target.get(key,(10**30,10**30,10**30)),(t,gate if gate is not None else 10**30,m['hit_issue_ps'][str(p)]))
   if y[idx] and m['next_control_ps'] is not None:controllead.append(m['next_control_ps']-t)
  for t,gate,issue in target.values():
   lead.append(issue-t)
   if gate<issue:openlead.append(issue-gate)
   else:gate_after+=1
  results[name]={'selected_nodes':n,'true_next_parents':tp,'precision':tp/n if n else None,'recall_all_fresh_next_parents':tp/totalfresh,'selected_nodes_per_query_mean':n/32,'unique_proposed_pages_per_wave_total':len(proposal),'next_wave_hit_pages':len(target),'page_precision':len(target)/len(proposal) if proposal else None,'score_ready_to_hit_read_issue':dist(lead),'baseline_open_gate_to_hit_read_issue':dist(openlead),'hit_pages_without_prior_open_gate':gate_after,'true_node_score_ready_to_next_control':dist(controllead)}
 allresults[str(B)]={'validated_queries':32,'validated_resource_ledgers':len(resourcechecks),'all_fresh_next_parents_after_prefix':totalfresh,'final_batch_fresh_next_parents':finalfresh,'actual_score_batches':dict(batchcounts),'mean_full_response_us':float(np.mean([d['latency_ps'] for d in runs])/1e6),'rules':results}
 savedrows.extend(rows);allmeta.extend(meta)
np.save('timed_features.npy',np.asarray(savedrows,np.float32));Path('timed_metadata.jsonl').write_text(''.join(json.dumps(m)+'\n' for m in allmeta));Path('timing_analysis.json').write_text(json.dumps(allresults,indent=2));print(json.dumps(allresults,indent=2))
