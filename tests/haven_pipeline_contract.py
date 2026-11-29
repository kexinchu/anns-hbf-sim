"""Independent integer-tick reference; no event-jump implementation reuse."""
import copy,json,pathlib,random,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from haven_pipeline import Resources,schedule


def tick_reference(jobs,c):
    # Per-job stage clocks and per-resource owners, advanced one tick at a time.
    stage=['outside']*len(jobs);ready=[j['arrival'] for j in jobs];owners={};occupied=0;finish={};trace=[]
    for t in range(100000):
        for resource in sorted(list(owners)):
            idx,left,s=owners[resource]
            if left!=t:continue
            del owners[resource];trace.append(dict(t=t,event='finish',id=jobs[idx]['id'],stage=s,resource=resource))
            if s=='egress':
                stage[idx]='done';occupied-=1;finish[jobs[idx]['id']]=t;trace.append(dict(t=t,event='release',id=jobs[idx]['id']))
            else:stage[idx]={'ingress':'media','compute':'sort','sort':'egress'}[s];ready[idx]=t
        for idx in sorted(range(len(jobs)),key=lambda i:(jobs[i]['arrival'],jobs[i]['id'])):
            if occupied<c.slots and stage[idx]=='outside' and jobs[idx]['arrival']<=t:
                occupied+=1;stage[idx]='ingress';ready[idx]=t;trace.append(dict(t=t,event='admit',id=jobs[idx]['id']))
        for i,j in enumerate(jobs):
            if stage[i]=='media' and j['media_ready']<=t:stage[i]='compute';ready[i]=max(ready[i],j['media_ready'])
        for resource,allowed in [('link',['ingress','egress']),('mac',['compute']),('sorter',['sort'])]:
            candidates=[i for i in range(len(jobs)) if stage[i] in allowed]
            if resource in owners or not candidates:continue
            i=min(candidates,key=lambda i:(ready[i],jobs[i]['id']));j=jobs[i];s=stage[i]
            if s in ['ingress','egress']:
                remaining=4*(j['candidates']+j['dim']) if s=='ingress' else 8*j['k'];duration=0
                while remaining>0:remaining-=c.link_bytes_per_tick;duration+=1
            elif s=='compute':duration=len(range(0,j['dim'],c.lanes))*j['candidates']*c.dimension_group_ticks
            else:duration=sum(c.sort_pass_ticks for _ in range(j['passes']))
            owners[resource]=(i,t+duration,s);stage[i]='running';trace.append(dict(t=t,event='start',id=j['id'],stage=s,resource=resource,end=t+duration))
        if len(finish)==len(jobs):return dict(completed=finish,trace=trace)
    raise AssertionError('tick reference timeout')


def audit(result,c):
    live=set();busy={};peak=0
    for row in result['trace']:
        i=row['id'];t=row['t'];event=row['event']
        if event=='admit':assert i not in live;live.add(i);peak=max(peak,len(live));assert peak<=c.slots
        elif event=='release':assert i in live;live.remove(i)
        elif event=='start':
            assert i in live and row['resource'] not in busy and row['end']>t
            busy[row['resource']]=(i,row['end'])
        elif event=='finish':assert busy.pop(row['resource'])==(i,t)
        else:raise AssertionError('unknown event')
    assert not live and not busy
    return peak

rng=random.Random(2911);cases=[]
for trial in range(150):
    c=Resources(rng.randint(1,3),8,rng.randint(4,32),rng.randint(1,4),rng.randint(1,3),rng.randint(1,5))
    jobs=[dict(id=i,arrival=rng.randrange(8),media_ready=rng.randrange(40),candidates=rng.randint(1,8),dim=rng.randint(1,9),k=1,passes=rng.randint(1,3)) for i in range(rng.randint(1,8))]
    r=schedule(jobs,c);ref=tick_reference(jobs,c)
    assert r['trace']==ref['trace'] and r['completed']==ref['completed'];audit(r,c)
    cases.append(r)
negative=0
base=dict(id=0,arrival=0,media_ready=0,candidates=8,dim=4,k=1,passes=1);c=Resources(1,8,16,2,1,1)
for field,value in [('candidates',9),('k',0),('dim',0),('passes',0),('arrival',-1),('media_ready',True)]:
    j=dict(base);j[field]=value
    try:schedule([j],c)
    except ValueError:negative+=1
    else:raise AssertionError('invalid input accepted')
for jobs in [[],[base,base]]:
    try:schedule(jobs,c)
    except ValueError:negative+=1
    else:raise AssertionError('invalid jobs accepted')
for field in vars(c):
    values=vars(c).copy();values[field]=0
    try:schedule([base],Resources(**values))
    except ValueError:negative+=1
    else:raise AssertionError('invalid capacity accepted')
assert schedule([base],c)['completed']=={0:21}
assert schedule([base,dict(base,id=1)],c)['completed']=={0:21,1:42}
assert schedule([dict(base,media_ready=50)],c)['completed']=={0:68}
r=schedule([base],c)
for event,field in [('start','end'),('finish','t')]:
    bad=copy.deepcopy(r);next(x for x in bad['trace'] if x['event']==event)[field]+=1
    try:audit(bad,c)
    except AssertionError:negative+=1
    else:raise AssertionError('invalid resource trace accepted')
report=dict(differential_cases=len(cases),hand_calculated_cases=3,negative_checks=negative,performance_ready=False)
print(json.dumps(report))
if len(sys.argv)>1:pathlib.Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+'\n')
