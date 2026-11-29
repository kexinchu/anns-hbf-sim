"""Uncalibrated stage scheduler. Media readiness is an external replay boundary."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Resources:
    slots: int
    entries: int
    link_bytes_per_tick: int
    lanes: int
    dimension_group_ticks: int
    sort_pass_ticks: int


def schedule(jobs, cfg):
    for value in vars(cfg).values():
        if type(value) is not int or value <= 0:
            raise ValueError('positive integer resource parameters required')
    required = {'id','arrival','media_ready','candidates','dim','k','passes'}
    if not jobs or any(set(j) != required for j in jobs):
        raise ValueError('explicit job fields required')
    if len({j['id'] for j in jobs}) != len(jobs):
        raise ValueError('duplicate job')
    for j in jobs:
        if any(type(v) is not int or v < 0 for v in j.values()):
            raise ValueError('nonnegative integer job fields required')
        if not 1 <= j['k'] <= j['candidates'] <= cfg.entries or not j['dim'] or not j['passes']:
            raise ValueError('invalid or oversized job')
    state = {j['id']:dict(j,stage='outside',ready=j['arrival']) for j in jobs}
    running = {}; active = set(); done = {}; trace = []; now = 0
    def record(event, j, **fields):
        trace.append(dict(t=now,event=event,id=j,**fields))
    while len(done) < len(jobs):
        # Completion before admission at equal timestamps permits immediate reuse.
        for resource in sorted(list(running)):
            end, i, stage = running[resource]
            if end != now: continue
            del running[resource];j=state[i];record('finish',i,stage=stage,resource=resource)
            if stage == 'egress':
                j['stage']='done';done[i]=now;active.remove(i);record('release',i)
            else:
                j['stage']={'ingress':'media','compute':'sort','sort':'egress'}[stage]
                j['ready']=now
        available = sorted((j for j in state.values() if j['stage']=='outside' and j['arrival']<=now),key=lambda j:(j['arrival'],j['id']))
        for j in available[:cfg.slots-len(active)]:
            active.add(j['id']);j['stage']='ingress';j['ready']=now;record('admit',j['id'])
        for j in state.values():
            if j['stage']=='media' and j['media_ready']<=now:
                j['stage']='compute';j['ready']=max(j['ready'],j['media_ready'])
        for resource, stages in [('link',('ingress','egress')),('mac',('compute',)),('sorter',('sort',))]:
            if resource in running: continue
            eligible=sorted((j for j in state.values() if j['stage'] in stages),key=lambda j:(j['ready'],j['id']))
            if not eligible:continue
            j=eligible[0];i=j['id'];stage=j['stage']
            if resource=='link':
                size=4*(j['candidates']+j['dim']) if stage=='ingress' else 8*j['k']
                duration=(size+cfg.link_bytes_per_tick-1)//cfg.link_bytes_per_tick
            elif resource=='mac':
                duration=j['candidates']*((j['dim']+cfg.lanes-1)//cfg.lanes)*cfg.dimension_group_ticks
            else:duration=j['passes']*cfg.sort_pass_ticks
            record('start',i,stage=stage,resource=resource,end=now+duration)
            running[resource]=(now+duration,i,stage);j['stage']='running'
        future=[v[0] for v in running.values()]
        future += [j['arrival'] for j in state.values() if j['stage']=='outside' and j['arrival']>now]
        future += [j['media_ready'] for j in state.values() if j['stage']=='media' and j['media_ready']>now]
        if len(done)==len(jobs):break
        if not future:raise RuntimeError('deadlock')
        now=min(future)
    return dict(completed=done,trace=trace,calibrated=False,performance_ready=False)
