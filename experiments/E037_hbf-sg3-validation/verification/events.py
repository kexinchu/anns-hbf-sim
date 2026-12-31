"""T133. Audit a complete E037 detailed trace without importing simulator code."""
from collections import Counter, defaultdict


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def ceildiv(n,d):
    return (n+d-1)//d


def inspect(events, inputs, expected, arrivals=None):
    """Replay only ledgers and invariant checks from observed events. Never predict completions."""
    cfg = events[0]
    summ = events[-1]
    require(cfg['kind']=='config' and summ['kind']=='summary','truncated')
    for key,val in expected.items():
        require(cfg[key]==val, f'ignored {key}')
    chn,dies,banks = [cfg[x] for x in ('channels','dies','banks')]
    lanes = dies*banks
    plane_count=cfg.get('planes',1)
    serial=cfg.get('serial_bank',0)
    grouped=banks//plane_count if serial else banks
    require(grouped and banks%plane_count==0,'plane grouping')
    require(cfg['pages_per_block']==256,'geometry')
    blocks=cfg['blocks_per_bank']
    require(4096*256*blocks*lanes==32*2**30,'capacity')
    rate=cfg['link_bytes_ns']
    require(rate in (188,192),'payload grade')
    core_ps=ceildiv(4096*1000,cfg['core_bytes_ns'])
    rprop=cfg['response_fixed_ps']
    tr=cfg['tr_ps']
    prop=cfg['core_propagation_ps']
    sk=cfg.get('sk_stages',0)
    lim=min(cfg['mocs'],cfg.get('port_ids',0) or 16384)
    def position(page):
        x,c=divmod(page,chn)
        g,k=divmod(x,lanes)
        die,lane=divmod(k,banks)
        block,row=divmod(g,256)
        return c,die,lane,block,row

    # Reconstruct both the cache set and its pinning lifetime, including
    # unsupported re-use of a page during an in-progress fill.
    tags=defaultdict(list)
    refs=Counter()
    filling=set()
    if cfg.get('warm'):
        for page,_,_ in inputs:
            key=position(page)[:3]
            if page not in tags[key]:
                tags[key].append(page)
            require(len(tags[key])<=2,'unsupported warm sample')
    records={}
    slots={}
    owners={}
    bounds=defaultdict(Counter)
    response_free=Counter()
    core_free=Counter()
    request_free=Counter()
    reply_issued={}
    media={}
    core={}
    io=Counter()
    egress=Counter()
    credit=Counter()
    busy_ids=set()
    live=set()
    parent_axes=defaultdict(set)
    parent_issued=defaultdict(set)
    parent_seen=defaultdict(set)
    parent_tail=Counter()
    beat_count=Counter()
    delivered={}
    states={}
    last_accept=Counter()
    accepted_at={}
    source={}
    decode={}
    submitted=set()
    eligible={}
    active=0
    finishes={}
    first_sense=None
    last_sense=0
    first_response=None
    admitted=Counter()
    done=set()
    high=Counter()
    totals=Counter()
    last=0
    for number,r in enumerate(events[1:-1],start=1):
        t,kind=r['at_ps'],r['kind']
        reason=f'{number} {kind} '
        require(t>=last,reason+'order')
        last=t
        a,c,req=r.get('attempt'),r.get('ch'),r.get('id')
        if kind=='submit':
            p=(r['page'],r['first64'],r['count64'])
            require(1<=req<=len(inputs) and inputs[req-1]==p and req not in submitted and
                    (cfg.get('producer_stride') or req==len(submitted)+1),reason+'input')
            require(0<=p[1]<p[1]+p[2]<=64 and p[0]<lanes*blocks*256*chn,reason+'range')
            if cfg.get('producer_stride') and req>cfg['qd']:
                require(finishes[req-cfg['qd']]==t,reason+'producer feedback')
            submitted.add(req)
            eligible[req]=max(t,(req-1)*cfg['pace_ps'] if arrivals is None else arrivals[req-1])
            require(r['not_before_ps']==eligible[req],reason+'arrival')
            live.add(req)
            high['qd']=max(high['qd'],len(live))
            require(len(live)<=cfg['qd'],reason+'QD')
        elif kind=='complete':
            p,i,n=inputs[req-1]
            require(req in live and t==parent_tail[req],reason+'completion')
            require(parent_seen[req]==parent_issued[req]==set(range(64*p+i,64*p+i+n)),reason+'sectors')
            live.remove(req)
            done.add(req)
            finishes[req]=t
        elif kind=='sector':
            x=r['addr']//64
            require(r['token']==x+1 and x not in parent_seen[req] and delivered.get((req,x))==t,reason+'data')
            parent_seen[req].add(x)
            parent_tail[req]=t
        elif kind=='core':
            key=(c,r['ticket'])
            require(media.get(key)==t and key not in core,reason+'media')
            idx=slots[key]
            bus=(c,idx[1]%cfg['cores'])
            require(r['bytes']==4096 and bus[1]==r['bus'],reason+'routing')
            require(r['start_ps']==max(core_free[bus],t) and r['end_ps']==r['start_ps']+core_ps,reason+'service')
            totals['wait']+=r['start_ps']-t
            core[key]=r['end_ps']+prop
            core_free[bus]=r['end_ps']
            bounds['core'][bus]+=core_ps
        elif kind=='handoff':
            ident=(req,r['cmd'],c,r['axi'],r['addr'],r['bytes'])
            _,_,_,axis,addr,n=ident
            require(t>=eligible[req],reason+'early handoff')
            require(req in live and (c,axis) not in busy_ids and axis not in parent_axes[req],reason+'AXI')
            require(a not in records and axis<16384 and addr%64==0 and n%64==0,reason+'attempt')
            page,first,count=inputs[req-1]
            require(page%chn==c and n==(64 if cfg['mode']=='split' else count*64),reason+'mode')
            z=set(range(addr//64,(addr+n)//64))
            require(len(z)==n//64 and not (z&parent_issued[req]) and
                    z<=set(range(page*64+first,page*64+first+count)),reason+'range')
            parent_issued[req]|=z
            parent_axes[req].add(axis)
            busy_ids.add((c,axis))
            credit[c]+=1
            high['ids']=max(high['ids'],credit[c])
            require(credit[c]<=lim,reason+'credit')
            require(t>=request_free[c],reason+'request link')
            request_free[c]=t+63
            records[a]=(ident,t)
            states[a]=kind
        else:
            (i,cmd,c0,ax,addr,size),issued=records[a]
            require(c0==c,reason+'channel')
            page=addr//4096
            pos=position(page)
            cache=pos[:3]
            group=(c,pos[1],pos[2]%grouped)
            previous=states[a]
            if kind in ('accepted','response'):
                require((req,r['cmd'],c,r['axi'],r['addr'],r['bytes'])==records[a][0],reason+'identity')
            if kind=='accepted':
                require(previous=='handoff' and t>=issued+cfg['request_ps'],reason+'request timing')
                admitted[c]+=1
                high['admission']=max(high['admission'],admitted[c])
                accepted_at[a]=number
            elif kind.startswith('sense-'):
                require(tuple(r[k] for k in ('ch','die','bank','block','row'))==pos,reason+'decode')
                ticket=(c,r['ticket'])
                if kind=='sense-issue':
                    require(previous=='accepted' and group not in owners and ticket not in slots,reason+'ordering')
                    require(accepted_at[a]>last_accept[group],reason+'inverted misses')
                    last_accept[group]=accepted_at[a]
                    require(page not in tags[cache],reason+'unnecessary sense')
                    if len(tags[cache])==2:
                        victim=next((tag for tag in tags[cache] if not refs[tag]),None)
                        require(victim is not None,reason+'both pinned')
                        tags[cache].remove(victim)
                    if first_sense is None:
                        first_sense=t
                    active+=1
                    high['sensing']=max(high['sensing'],active)
                    tags[cache].append(page)
                    filling.add(page)
                    refs[page]+=1
                    owners[group]=(ticket,a,t)
                    slots[ticket]=pos
                    bounds['sense'][group]+=tr+core_ps+prop
                    high['owned']=max(high['owned'],len(owners))
                else:
                    tag,attempt,beg=owners[group]
                    require((ticket,a)==(tag,attempt),reason+'owner')
                    if kind=='sense-media-finish':
                        require(previous=='sense-issue' and t-beg==tr,reason+'tR')
                        media[ticket]=t
                        active-=1
                        last_sense=t
                    elif kind=='sense-finish':
                        require(previous=='sense-media-finish' and core[ticket]==t,reason+'hold time')
                        del owners[group]
                        filling.remove(page)
                        source[a]=t
                    else:
                        raise AssertionError(reason+'unknown sense')
            elif kind=='cache-hit':
                require(previous=='accepted' and page in tags[cache] and page not in filling,reason+'invalid hit')
                refs[page]+=1
                totals['hits']+=1
                source[a]=t+cfg['cache_access_ps']
            elif kind=='decode-start':
                require(sk and t>=source[a] and a not in decode,reason+'early ECC')
                decode[a]=t
            elif kind=='decode-ready':
                require(previous=='decode-start' and t-decode[a]==100_000,reason+'ECC latency')
                source[a]=t
            elif kind=='egress-ready':
                require(t>=source[a] and (not sk or previous=='decode-ready'),reason+'early egress')
                require(refs[page]>0,reason+'lease')
                refs[page]-=1
                egress[c]+=size
                io[c]+=1
                require(io[c]<=cfg['egress_entries'] and egress[c]<=cfg['egress_bytes'],reason+'egress')
            elif kind=='response-issue':
                require(previous=='egress-ready' and t>=response_free[c],reason+'return overlap')
                dur=ceildiv(size*1000,rate)
                reply_issued[a]=t
                if first_response is None:first_response=t
                response_free[c]=t+dur
                bounds['response'][c]+=dur
            elif kind=='beat':
                k=r['index']
                require(previous in ('response-issue','beat') and k==beat_count[a] and k<size//64,reason+'index')
                require(t==reply_issued[a]+ceildiv((k+1)*64000,rate)+rprop,reason+'beat time')
                require(r['token']==addr//64+k+1,reason+'token')
                beat_count[a]+=1
            elif kind=='delivered':
                require(previous=='beat' and beat_count[a]==size//64,reason+'count')
                require(t==reply_issued[a]+ceildiv(size*1000,rate)+rprop,reason+'tail')
                for x in range(addr//64,(addr+size)//64):
                    delivered[i,x]=t
                admitted[c]-=1
                credit[c]-=1
                busy_ids.remove((c,ax))
                egress[c]-=size
                io[c]-=1
            elif kind=='response':
                require(previous=='delivered' and delivered[i,addr//64]==t,reason+'host')
            else:
                raise AssertionError(reason+'unexpected event')
            if kind in ('cache-hit','egress-ready','response-issue','delivered'):
                require((r['egress_bytes'],r['egress_entries'])==(egress[c],io[c]),reason+'egress count')
            states[a]=kind
    require(not live and len(done)==len(inputs) and len(submitted)==len(inputs),'logical drain')
    require(not any(credit.values()) and not busy_ids and not owners and not filling,'resource drain')
    require(not any(egress.values()) and not any(io.values()) and not any(refs.values()),'storage drain')
    require(set(states.values())=={'response'} and len(slots)==len(media)==len(core),'drain')
    require(last==summ['elapsed_ps'] and summ['drained'],'time')
    require(high['qd']==summ['peak_qd'] and len(records)==summ['commands']==len(core)+totals['hits'],'commands')
    require(summ['senses']==len(core) and summ['cache_hits']==totals['hits'],'service')
    require(summ['useful_bytes']==sum(k*64 for _,_,k in inputs)==sum(beat_count.values())*64,'bytes')
    require(active==0 and not any(admitted.values()),'nonzero admissions')
    expect=dict(requests=len(done),peak_sensing=high['sensing'],peak_port=high['ids'],peak_accepted=high['admission'],
                first_sense_ps=first_sense or 0,last_sense_ps=last_sense,core_wait_ps=totals['wait'],
                core_busy_ps=len(core)*core_ps,decodes=len(decode),beats=sum(beat_count.values()),
                max_link_ps=max(bounds['response'].values()),link_busy_ps=sum(bounds['response'].values()),
                first_response_issue_ps=first_response,last_response_ps=last)
    require(all(summ[k]==v for k,v in expect.items()),'instrumentation')
    limits={name:max(v.values()) for name,v in bounds.items()}
    require(max(limits.values())<=last,'impossible completion')
    return dict(t_ps=last,requests=len(done),commands=len(records),hits=totals['hits'],senses=len(core),
                high=dict(high),lower_ps=limits,bytes=summ['useful_bytes'])
