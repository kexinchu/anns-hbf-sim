"""Independent scalar/reference and event-contract replay. No runner imports."""
import hashlib,json

def distance(f,q,i):
    total=0
    for j in range(f['d']): total+=(f['vectors'][i][j]-q[j])**2
    return total

def reference(f,q,beam,width):
    active=set();expanded=set();pool=[];required={i//2 for i in f['seeds']};decisions=[]
    for _ in range(1000):
        new=set()
        for p in required:new.update(f['pages'][p])
        new-=active;active|=new
        pool=sorted(set(pool)|new,key=lambda i:(distance(f,q,i),i))[:beam]
        selected=[i for i in pool if i not in expanded][:width]
        decisions.append((pool[:],selected))
        if not selected:return decisions
        expanded.update(selected)
        required={j//2 for i in selected for j in f['edges'][i] if j not in active}
    raise AssertionError('reference termination')

def audit(f,blob,events,bridge_rows):
    def ck(ok,msg):
        if not ok:raise AssertionError(msg)
    c=events[0];q=c['query'];mode=c['mode'];pending={};tasks={};completed={};visible=set();cache={}
    ck(c['fixed']==f['n']*64+len(f['pages'])*32+c['beam']*16+c['slots']*64+256,'fixed reservation mismatch')
    active=set();expanded=set();fresh=set();pool=[];required=set();decisions=[];done=False;peak=0;last=-1;gpu=0;reads=0;scored=0
    receipts={x['id']:x for x in bridge_rows if x.get('type')=='admission' and x['accepted']}
    completions=[x for x in bridge_rows if x.get('type')=='complete'];seen_completions=[]
    expected_epoch=0;expected_demand={i//2 for i in f['seeds']};eager_pending=False
    for e in events:
        t=e['t'];k=e['event'];ck(t>=last,'clock reversal');last=t
        if k=='epoch':
            ck(not done and e['epoch']==expected_epoch and set(e['demand'])==expected_demand,'wrong demand/edge causality')
            required=set(e['demand'])
        elif k=='issue':
            rid=e['id'];p=e['page'];ck(not done and rid not in pending and rid not in completed,'duplicate/post-stop issue')
            a=receipts.get(rid,{});ck(a.get('page')==p and a.get('address')==e['address'],'admission mapping')
            ck(e['address']==(len(f['pages'])-1-p if c['reverse'] else p)*4096,'physical mapping')
            ck(e['not_before']==a['not_before'] and e['not_before']>t and e['known']==t,'issue causality')
            ck(e['bytes']==4096,'issue byte count')
            if e['kind']=='demand':ck(p in required,'unknown demand')
            else:
                ck(mode!='A' and e['source'] in required and p in f['directory'][e['source']][:c['r']],'prefetch provenance')
            ck(p not in [x['page'] for x in pending.values()] and p not in [x['page'] for x in tasks.values()],'duplicate inflight page')
            pending[rid]=e;reads+=4096
            ck(reads//4096<=c.get('max_reads',128),'read budget exceeded')
        elif k=='complete':
            rid=e['id'];ck(rid in pending,'duplicate/unknown completion');issue=pending.pop(rid)
            ck(e['page']==issue['page'] and t>=e['at']>=issue['not_before'],'completion causality')
            completed[rid]=issue;tasks[rid]=issue
            seen_completions.append({'type':'complete','id':rid,'page':e['page'],'t':e['at']})
        elif k=='visible':
            rid=e['id'];p=e['page'];ck(rid in completed and rid not in visible,'visibility before completion')
            ck(e['bytes']==4096 and e['sha256']==hashlib.sha256(blob[p*4096:(p+1)*4096]).hexdigest(),'payload mismatch')
            visible.add(rid)
        elif k=='score_start':
            ck(e['id'] in visible and e['start']>=t and e['start']>=gpu,'score before visible/compute overlap')
            ck(e['end']-e['start']==c['compute'],'compute charge');gpu=e['end'];tasks[e['id']]=dict(tasks[e['id']],end=e['end'])
        elif k=='score':
            rid=e['id'];p=e['page'];ck(rid in tasks and t>=tasks[rid]['end'],'early/duplicate score')
            expected=[[i,distance(f,q,i),f['edges'][i]] for i in f['pages'][p]]
            ck(e['scores']==expected and p==tasks[rid]['page'],'distance/payload/adjacency mismatch')
            tasks.pop(rid);cache[p]=rid;scored+=len(expected)
            ck(scored<=c.get('max_scores',256),'score budget exceeded')
        elif k=='evict':ck(e['page'] in cache,'invalid eviction');cache.pop(e['page'])
        elif k=='activate':
            p=e['page'];ck(not done and p in cache,'activation before score/after stop')
            if e['reason']=='demand':ck(p in required,'B candidate leakage')
            else:
                ck(mode=='C' and all(set(f['pages'][x])<=active or x in cache for x in required),'illegal eager activation')
                eager_pending=True
            ids=set(f['pages'][p])-active;ck(set(e['ids'])==ids and len(e['ids'])==len(ids),'activation membership')
            fresh|=ids;active|=ids
        elif k=='decision':
            ck(not done and all(set(f['pages'][p])<=active for p in required),'decision before demands')
            if mode=='C':ck(all(set(f['pages'][p])<=active for p in cache),'missing C activation')
            expected=sorted(set(pool)|fresh,key=lambda i:(distance(f,q,i),i))[:c['beam']]
            chosen=[i for i in expected if i not in expanded][:c['width']]
            ck(e['frontier']==expected and e['selected']==chosen,'frontier/selection mismatch')
            pool=expected;fresh=set();expanded.update(chosen);decisions.append((pool[:],chosen));eager_pending=False
            expected_epoch+=1;expected_demand={j//2 for i in chosen for j in f['edges'][i] if j not in active}
        elif k=='query_done':
            ck(decisions and not decisions[-1][1] and e['ids']==pool[:3] and e['expanded']==sorted(expanded),'premature/wrong stop');done=True
        elif k=='budget':
            used=c['fixed']+(len(pending)+len(tasks)+len(cache))*4224
            ck(e['frames']==len(pending)+len(tasks) and e['cached']==len(cache) and e['used']==used,'resource ledger mismatch')
            ck(e['frames']<=c['slots'] and len(cache)<=c['cache_pages'] and used<=c['budget'],'resource budget exceeded');peak=max(peak,used)
        elif k=='drained':
            ck(done and not pending and not tasks and not eager_pending,'undrained query')
            ck(e['read_bytes']==reads==e['delivered_bytes']==len(visible)*4096 and e['peak']==peak,'byte/peak accounting')
        elif k!='config':raise AssertionError('unknown event '+k)
    ck(events[-1]['event']=='drained','missing drain');ck(seen_completions==completions,'backend completion mismatch')
    ck(len(receipts)==len(completed),'unaccounted backend request')
    if mode in 'AB':ck(decisions==reference(f,q,c['beam'],c['width']),'A/B reference mismatch')
    gt=sorted(range(f['n']),key=lambda i:(distance(f,q,i),i))[:3]
    return dict(scored_vectors=scored,decisions=len(decisions),recall_at_3=len(set(pool[:3])&set(gt))/3,read_bytes=reads,peak_bytes=peak,eager_activations=sum(x['event']=='activate' and x['reason']=='eager' for x in events))
