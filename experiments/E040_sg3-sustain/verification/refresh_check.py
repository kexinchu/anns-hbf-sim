"""Independent pass over P1 timings, every emitted page and every old-version read."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import argparse, csv, json
import numpy as np
from baseline import ROOT, BASE, HERE, N, TICKS, LIMIT, rows, digest
from sweep import RUN, load, verify_run, ledger

POLICIES=('batch8','slice8','meta','slice1','auto8')


def plan(raw,rep):
    scale=Fraction('14.56128')*3000/67
    d=[list(map(int,line.split())) for line in (raw/f'plan{rep}.txt').read_text().splitlines()]
    history=load(HERE/'baseline-001.json')['cases'][rep]['alarms']
    expected=[[a['epoch'],a['logical_key'],2040*256+a['logical_key']%256] for a in history]
    assert d[32:]==[[len(expected)],*expected]
    prices=rows(RUN/'gpu-002/raw/cost.csv')[32*rep:32*(rep+1)]
    bills=rows(BASE/'raw/input/fees.csv')[32*rep:32*(rep+1)]
    for i,(f,r) in enumerate(zip(bills,prices,strict=True)):
        x=round(r['publish_extra_ns']*scale)
        y=round(r['cq_extra_ns']*scale)
        assert d[i]==[i+1,x,y]
        f['publish_ticks']+=x
        f['pre_ticks']+=y
    return bills,expected


def check_move(records,job,launch,policy,end):
    e,k,t=job
    width=1 if policy=='slice1' else 8
    expected_work=2_000_000+2*(32_000*width+2000)+100_000+100_000_000
    die=k%16*4+(k//16)%4
    assert all((x['epoch'],x['key'],x['target'],x['die'])==(e,k,t,die) for x in records)
    assert records[0]['stage']=='request' and records[0]['ps']==(launch['ticks']+2)//3
    assert records[0]['acks']>=launch['acks']
    assert records[1]['stage']=='pause' and records[1]['ps']==records[0]['ps']
    assert records[-1]['stage']=='free'
    work=wait=copies=finished=0
    previous=None
    gap=None
    for i,r in enumerate(records):
        s=r['stage']; now=r['ps']
        if previous is not None:
            assert now>=previous['ps'] and r['acks']>=previous['acks']
        assert 0<=r['acks']<=N and 0<=r['reads']<=128
        if s not in ('request','pause'):assert r['reads']==0
        if s=='pause':
            assert previous['stage'] in ('request','program','commit')
            if previous['stage']=='program':
                assert policy!='batch8' and now-previous['ps']==gap
        if s=='autoerase':
            assert i==2 and policy=='auto8' and previous['stage']=='pause'
        if s=='sense':
            assert previous['stage'] in ('pause','autoerase','program')
            if previous['stage']=='autoerase':
                assert now-previous['ps']==1_000_000_000
                work+=1_000_000_000
            if previous['stage']=='program':
                assert now==previous['ps'] and (policy=='batch8' or previous['ps']*3>end)
        if s=='program':
            assert previous['stage']=='sense'
            gap=now-previous['ps']
            assert gap>=expected_work
            work+=gap;copies+=width
            if now*3<=end:finished+=width
        if s=='commit':
            assert previous['stage']=='program' and now==previous['ps'] and copies==2048
        if s=='erase':
            assert previous['stage'] in ('commit','pause') and r['refs']==0 and copies==2048
        if s=='free':
            assert previous['stage']=='erase' and not r['refs'] and i==len(records)-1
            assert now-previous['ps']==(8//width)*1_000_000_000
            work+=now-previous['ps']
        if previous and previous['stage']=='pause':
            assert s in ('sense','autoerase','erase')
            wait+=now-previous['ps']
        assert copies==r['pages']
        previous=r
    assert copies==2048 and sum(r['stage']=='autoerase' for r in records)==int(policy=='auto8')
    commit,=[r for r in records if r['stage']=='commit']
    return dict(epoch=e,key=k,die=die,target=t,request_ps=records[0]['ps'],commit_ps=commit['ps'],
                erase_ps=records[-2]['ps'],free_ps=records[-1]['ps'],refs=commit['refs'],work=work,
                quiesce=wait,pending=2048-finished)


def audit(raw,policy,rep):
    folder=raw/f'{policy}-r{rep}'
    fees,ops=plan(raw,rep)
    m=load(folder/'stats.json')
    receipt=load(folder/'receipt.json')
    assert receipt['returncode']==0 and not receipt['stderr']
    assert receipt['command']==list(map(str,[raw/'anns_sg3_replay','--maintenance',policy,
        raw/f'plan{rep}.txt','--limits',8,1000,4096,1000,'--gpu-sq',BASE/'raw/input',rep,2,0,folder]))
    result=ledger(folder,rep,fees,(8,1000,4096,1000),migrate=True)
    end=result['ticks']
    assert m['maintenance']==policy
    assert m['width']==(1 if policy=='slice1' else 8)
    assert m['moves']==(0 if policy=='meta' else len(ops))
    assert m['old_erases']==8*m['moves'] and m['target_erases']==(80 if policy=='auto8' else 0)
    assert m['maintenance_pages']==2048*m['moves']
    assert m['core_busy_ps']==32_000*(m['senses']+2*m['maintenance_pages'])
    assert m['link_busy_ps']==N*21_334
    groups=rows(folder/'groups.csv')
    launches=rows(folder/'launches.csv')
    snaps=rows(folder/'snapshots.csv')
    assert len(launches)==len(snaps)==32
    assert all(x['acks']<=y['acks'] for events in (snaps,launches) for x,y in zip(events,events[1:]))
    cmds=np.memmap(BASE/f'raw/input/commands{rep}.bin','<u4','r').reshape(N,4)
    ack=np.memmap(folder/'ack.u32','<u4','r')
    actual=np.memmap(folder/'physical.u32','<u4','r')
    assert len(actual)==N
    rank=np.empty(N,dtype=np.int32);rank[ack]=np.arange(N,dtype=np.int32)
    t=0;pos=0
    with (folder/'moves.csv').open() as f:
        records=defaultdict(list)
        prev_ps=0
        for line in csv.DictReader(f):
            r={k:int(x) if k!='stage' else x for k,x in line.items()}
            assert r['ps']>=prev_ps
            prev_ps=r['ps']
            records[r['key']].append(r)
    jobs={}
    if policy!='meta':
        for op in ops:
            j=check_move(records[op[1]],op,launches[op[0]-1],policy,end)
            jobs[j['key']]=j
    assert len(records)==len(jobs)==m['moves']
    before=defaultdict(list)
    changed=0
    for i,(g,fee,snap,start) in enumerate(zip(groups,fees,snaps,launches,strict=True)):
        t=max(t,g['publish'],groups[i-2]['end'] if i>=2 else 0)+fee['publish_ticks']
        assert snap['ticks']==t<=g['first'] and start['ticks']==g['core']
        assert snap['epoch']==start['epoch']==i+1
        n=g['pages']
        order=rank[pos:pos+n]
        assert snap['acks']<=int(order.min()) and int(order.max())<start['acks']
        cmd=cmds[pos:pos+n]
        pages=(cmd[:,0]>>6)*16+(cmd[:,2]&15)
        public=(pages//524288)*256+pages%256
        for k,j in jobs.items():
            pick=public==k//2048*256+k%256
            if j['commit_ps']*3<=t:
                pages[pick]=j['target']//256*65536+pages[pick]%524288
                changed+=int(pick.sum())
            else:
                before[k].append((t,order[pick].copy()))
        np.testing.assert_array_equal(actual[pos:pos+n],pages)
        pos+=n
    assert pos==N and m['remapped']==changed
    for k,j in jobs.items():
        rr=records[k]
        stamps=np.array([r['ps']*3 for r in rr],dtype=np.int64)
        counters=np.array([r['acks'] for r in rr],dtype=np.int64)
        old_snap=np.array(sorted(t for t,x in before[k] for _ in x),dtype=np.int64)
        old_rank=np.sort(np.concatenate([x for _,x in before[k]]))
        expected=np.searchsorted(old_snap,stamps,side='left')-np.searchsorted(old_rank,counters,side='left')
        np.testing.assert_array_equal(expected,[r['refs'] for r in rr])
        assert np.min(expected)>=0 and np.max(expected)<=2*524288
    assert sum(j['refs'] for j in jobs.values())==m['old_at_commit']
    assert sum(j['work'] for j in jobs.values())==m['die_work_ps']
    assert sum(j['quiesce'] for j in jobs.values())==m['quiesce_ps']
    assert sum(j['pending'] for j in jobs.values())==m['pending_programs']
    assert sum(j['free_ps']*3>end for j in jobs.values())==m['backlog']
    finish=max([end]+[j['free_ps']*3 for j in jobs.values()])
    assert finish==m['drain_ticks']
    result.update(drain_ticks=finish,drained_qps=1024*TICKS/finish,remapped=changed,backlog=m['backlog'],
                  pending=m['pending_programs'],refs=m['old_at_commit'],jobs=list(jobs.values()),
                  move_events=sum(map(len,records.values())))
    return result


def main(folder):
    m=verify_run(folder)
    assert m['dataset']['sha256']==digest(BASE/'run.json')
    assert m['dataset']['gpu_manifest']==digest(RUN/'gpu-002/run.json')
    raw=folder/'raw'
    for name,h in m['source_versions']['sha256'].items():
        f=Path(name)
        assert digest(raw/f.name if f.name=='anns_sg3_replay' else raw/'source'/f.name)==h
    cases=[audit(raw,p,r) for p in POLICIES for r in range(2)]
    print(json.dumps(dict(manifest=digest(folder/'run.json'),cases=cases),indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('run')
    if not __debug__:raise SystemExit(1)
    main(RUN/cli.parse_args().run)
