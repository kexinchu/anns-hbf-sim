"""Original q0 CPU page replay with sampled severe-state wire backpressure."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from importlib import util
import json
import os
from pathlib import Path
import struct
import subprocess

ROOT=Path(__file__).resolve().parents[2]
spec=util.spec_from_file_location('stack_replay',ROOT/'calibration/laion-stack-channels/replay.py')
stack=util.module_from_spec(spec)
spec.loader.exec_module(stack)
ARMS=('ivf','graph-exact')
RELEASES={
    'wire':('rolling_page_server-thermal-wire-4ca4db86','4ca4db86b047348f8ec73851127513030f7c2b97dddc5ef8adc6f5f808a8339e'),
    'page':('rolling_page_server-recovery-4a9854f2','4a9854f21fa44fc24c8905af0659eabbc5ae8bbd7f17139a1d2ed0168fd910b6')
}
PAGE=4096
PROFILE=('layers 4 ambient_mC 84000 capacity_nJ_per_K 1000 vertical_uW_per_K 2000000 '
         'sink_uW_per_K 1000000 sample_ps 10000 sense_pJ 1000000 program_pJ 0 erase_pJ 0 '
         'lane_layers 0 2 1 3 layer_power_uW 0 0 0 0\n')


def prepare(args,arm):
    base=args.work/arm
    rounds,pages,answer=stack.archive.prepare_input(args.closure,base,arm)
    raw=(base/'local.protocol').read_text()
    assert raw.endswith('RD-PHYS\nDRAIN\nQUIT\n')
    (base/'protocol').write_text(raw.removesuffix('RD-PHYS\nDRAIN\nQUIT\n')+'DRAIN\nFTL\nRET\nRD-PHYS\n'
                               +'THERM-IO\n'+''.join(f'THERM {i}\n' for i in range(4))+'QUIT\n')
    (base/'stack.thermal').write_text(PROFILE)
    fixture=json.loads((args.closure/arm/'result.json').read_text())
    query_pair=stack.npy_prefix(args.vectors/'query.npy','<f4',512,4096)
    assert hashlib.sha256(query_pair).hexdigest()==fixture['queries_sha256']
    truth=list(struct.unpack('<10q',stack.npy_prefix(args.vectors/'truth.npy','<i8',10,80)))
    assert answer==truth
    return rounds,pages,answer,struct.unpack('<512f',query_pair[:2048])


def run(args,arm,name):
    server=args.binaries/RELEASES[name][0]
    assert stack.archive.sha(server)==RELEASES[name][1]
    root=args.work/arm
    out=root/name
    out.mkdir(parents=True,exist_ok=True)
    payload=out/'q0.payload.bin'
    if not payload.exists():
        payload.symlink_to((root/'q0.payload.bin').resolve())
    cmd=[server,root/'corpus.pages','--ftl','0','2','1','2720000','75000000','2000000000','1','--ocp-single-stack',
         '--retention','86400000000000000','85000','0','--thermal-profile',root/'stack.thermal',
         '--thermal-io','84500','85000','85500','130000','50000','400000000']
    (out/'argv.json').write_text(json.dumps(list(map(str,cmd)))+'\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    with (root/'protocol').open() as src,(out/'local.stdout').open('w') as dst,(out/'stderr').open('w') as err:
        subprocess.run(cmd,env={**env,'HBF_FTL_TRACE':str(out/'local.trace'),'HBF_PAYLOAD_IMAGE':str(payload)},
                       stdin=src,stdout=dst,stderr=err,text=True,check=True,timeout=1200)
    assert stack.archive.sha(server)==RELEASES[name][1]
    receipt=dict(server_sha256=stack.archive.sha(server),protocol_sha256=stack.archive.sha(root/'protocol'),
                 profile_sha256=stack.archive.sha(root/'stack.thermal'),trace_sha256=stack.archive.sha(out/'local.trace'),
                 response_sha256=stack.archive.sha(out/'local.stdout'))
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-thermal-wire')
    p.add_argument('--closure',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-cuda-physical-verified')
    p.add_argument('--binaries',type=Path,default=ROOT/'build/hbf-ftl-audit')
    p.add_argument('--vectors',type=Path,default=ROOT/'build/laion-ivf/graph-v1')
    p.add_argument('--results',type=Path,default=Path(__file__).parent)
    p.add_argument('--reuse',action='store_true')
    args=p.parse_args()
    prepared={arm:prepare(args,arm) for arm in ARMS}
    if not args.reuse:
        with ThreadPoolExecutor(max_workers=2) as workers:
            jobs=[workers.submit(run,args,arm,version) for arm in ARMS for version in RELEASES]
            for j in jobs:
                j.result()
    report={'servers':RELEASES,'thermal_profile':PROFILE,'tasks':{}}
    for arm in ARMS:
        pair={v:audit(args,arm,v,*prepared[arm]) for v in RELEASES}
        a,b=pair.values()
        for key in ('answer','q0_payload_sha256','query_wait_ps','per_round_sha256','logical_pages','actual_nand_issues_by_height','identical_prefix_sha256'):
            assert a[key]==b[key],key
        assert a['first_severe_epoch']['start_ps']==b['first_severe_epoch']['start_ps']
        assert a['first_severe_epoch']['fg_done']==a['first_severe_epoch']['local_senses']==0
        assert b['first_severe_epoch']['fg_done']==8 and b['first_severe_epoch']['local_senses']==4
        common_window=min(a['first_severe_epoch']['end_ps'],b['first_severe_epoch']['end_ps'])-a['first_severe_epoch']['start_ps']
        for variant in pair.values():
            first=variant['first_severe_epoch']
            first['common_first_severe_duration_ps']=common_window
            first['senses_in_common_first_severe_window']=sum(0<=t<common_window for t in first.get('sense_issued_after_trip_ps',[]))
        assert a['first_severe_epoch']['senses_in_common_first_severe_window']==0
        assert b['first_severe_epoch']['senses_in_common_first_severe_window']==4
        report['tasks'][arm]=pair
    (args.results/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def wire_trace(out,version,pages):
    events=out/'local.trace'
    prefix=hashlib.sha256()
    mode='Normal'
    epochs=[]
    active=None
    commands={}
    held={}
    global_wait=[]
    senses=Counter()
    endings={}
    core={}
    hands=0
    accepted=Counter()
    responded=Counter()
    for line in events.open():
        v=line.split()
        kind=v[0]
        if not epochs and active is None and kind!='WIRE':
            prefix.update(line.encode())
        if kind=='THERM-MODE':
            t=int(v[1])
            assert v[2]==mode
            if v[3]=='Severe':
                assert active is None
                active=dict(start_ps=t,trip_mc=float(v[4]),held_by_channel={},already_accepted_responses=0,
                            earlier_handoff_responses=0,local_senses=0,cache_hits=0,fg_done=0)
            elif mode=='Severe':
                assert active is not None and v[3] in ('Light','Normal')
                active.update(end_ps=t,cool_mc=float(v[4]))
                epochs.append(active)
                active=None
            mode=v[3]
        elif kind=='WIRE':
            t,action,cmd,unit,ch=int(v[1]),v[2],int(v[3]),int(v[4]),int(v[5])
            assert version=='wire' and v[6:]==['ordinary','R','64','0']
            if action=='handoff':
                assert mode in ('Normal','Light') and cmd not in commands
                if unit in held:
                    assert held.pop(unit)<=t
                commands[cmd]=(t,False)
                hands+=1
            elif action=='accepted':
                tx,accepted_time=commands[cmd]
                assert accepted_time is False and tx<=t
                commands[cmd]=(tx,t)
                accepted[mode]+=1
            elif action=='response':
                tx,at=commands.pop(cmd)
                assert at is not False and tx<=at<=t
                responded[mode]+=1
                if active:
                    assert tx<active['start_ps']
                    active['earlier_handoff_responses']+=1
                    active['already_accepted_responses']+=at<active['start_ps']
            elif action=='held':
                assert active and cmd==0
                active['held_by_channel'].setdefault(ch,t)
                held.setdefault(unit,t)
            else:
                raise ValueError(action)
        elif kind=='NAND':
            action,t=v[1],int(v[2])
            ch,die,bank,block,row=map(int,v[4:])
            layer=die*2+ch
            if action=='sense-issue':
                senses[layer]+=1
                if active:
                    active['local_senses']+=1
                    if not epochs:
                        active.setdefault('sense_issued_after_trip_ps',[]).append(t-active['start_ps'])
            elif action=='cache-hit':
                if active:
                    active['cache_hits']+=1
            elif action=='sense-finish':
                assert (ch,t) not in endings
                endings[ch,t]=layer
            else:
                assert action=='sense-media-finish'
        elif kind=='CORE':
            ch,link,arrival,start,end=map(int,v[1:])
            assert link==0 and (ch,end) not in core and arrival<=start and end-start==256000
            core[ch,end]=(start-arrival,end-start)
        elif kind=='IO-ADMIT':
            assert v[2]=='FG' and v[5]==mode and mode in ('Normal','Light')
            global_wait.append(int(v[6]))
        elif kind=='FG-COMPLETE' and active:
            active['fg_done']+=1
    assert active is None and epochs and len(global_wait)==len(pages) and set(senses)==set(range(4))
    assert core.keys()==endings.keys() and len(core)==len(pages)
    lanes=[Counter() for _ in range(4)]
    for key,(wait,busy) in core.items():
        lane=lanes[endings[key]]
        lane.update(transfers=1,queue_ps=wait,busy_ps=busy)
    assert [v['transfers'] for v in lanes]==[senses[i] for i in range(4)]
    if version=='wire':
        assert not commands and not held and hands==sum(accepted.values())==sum(responded.values())==len(pages)*64
        assert any(e['held_by_channel'] for e in epochs) and sum(e['already_accepted_responses'] for e in epochs)>0
    else:
        assert hands==0
    return dict(epochs=epochs,identical_prefix_sha256=prefix.hexdigest(),
                actual_nand_issues_by_height=[senses[i] for i in range(4)],core_by_height=lanes,
                global_admits=len(global_wait),global_wait_sum_ps=sum(global_wait),global_wait_max_ps=max(global_wait),
                ordinary_64B_handoffs=hands if version=='wire' else None,
                already_accepted_responses_while_severe=sum(e['already_accepted_responses'] for e in epochs) if version=='wire' else None,
                wire_held_events=sum(len(e['held_by_channel']) for e in epochs) if version=='wire' else None,
                wire_held_union_ps=sum(e['end_ps']-min(e['held_by_channel'].values()) for e in epochs if e['held_by_channel']) if version=='wire' else None,
                sum_severe_ps=sum(e['end_ps']-e['start_ps'] for e in epochs),severe_epochs=len(epochs))


def audit(args,arm,version,rounds,pages,answer,query):
    out=args.work/arm/version
    assert not (out/'stderr').stat().st_size
    receipt=json.loads((out/'receipt.json').read_text())
    assert receipt['server_sha256']==RELEASES[version][1]==stack.archive.sha(args.binaries/RELEASES[version][0])
    for field,path in [('protocol',out.parent/'protocol'),('profile',out.parent/'stack.thermal'),
                       ('trace',out/'local.trace'),('response',out/'local.stdout')]:
        assert receipt[field+'_sha256']==stack.archive.sha(path)
    _,meta=stack.archive.parse_local(out,rounds,pages,answer)
    info=wire_trace(out,version,pages)
    epochs=info.pop('epochs')
    per_round=[]
    hashes=[]
    latest=0
    waits=0
    staged={}
    scores=[]
    seen=set()
    ther={}
    dst=args.results/f'{arm}-{version}-epochs.jsonl.gz'
    with dst.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
        for e in epochs:
            compressed.write((json.dumps(e,separators=(',',':'))+'\n').encode())
    for line in (out/'local.stdout').open():
        op,*v=line.split()
        if op=='PAGE':
            addr,size,tick=map(int,v[:3])
            page,off=divmod(addr,PAGE)
            raw=bytes.fromhex(v[3])
            assert not off and size==len(raw)==PAGE and page not in seen
            seen.add(page)
            staged[page]=raw
            for j,vec in enumerate(struct.iter_unpack('<512f',raw)):
                scores.append((sum((a-b)*(a-b) for a,b in zip(vec,query)),page*2+j))
        elif op=='WAIT':
            now=int(v[0])
            waits+=now-latest
            latest=now
        elif op=='READ':
            now,n,repeat,cross,peak=map(int,v)
            group=rounds[len(per_round)]
            assert staged.keys()==set(group) and n==len(group) and repeat==cross==0 and peak==8
            h=hashlib.sha256()
            for page in group:
                h.update(struct.pack('<Q',page));h.update(staged[page])
            hashes.append(h.hexdigest())
            staged.clear()
            overlaps=[e for e in epochs if latest<e['end_ps'] and e['start_ps']<now]
            severe_overlap=sum(min(e['end_ps'],now)-max(e['start_ps'],latest) for e in overlaps)
            assert 0<=severe_overlap<=now-latest
            per_round.append(dict(start_ps=latest,end_ps=now,media_ps=now-latest,severe_overlay_ps=severe_overlap,
                                  pages=n,epochs_overlapping=len(overlaps)))
            latest=now
        elif op=='RD-PHYS':
            rd=list(map(int,v))
            assert rd[:3]==[len(pages),0,len(pages)]
        elif op=='FTL':
            assert list(map(int,v))==[0]*6
        elif op=='RET':
            assert list(map(int,v))==[0]*4
        elif op=='THERM-IO':
            assert v[0] in ('Light','Normal') and v[1:3]==['0','1']
            assert int(v[3])==len(pages) and int(v[4])==int(v[8])==0
            assert list(map(int,v[6:8]))==[info['global_wait_sum_ps'],info['global_wait_max_ps']]
        elif op=='THERM':
            ther[int(v[0])]=list(map(int,v[3:]))
        elif op=='DRAIN':
            assert int(v[0])==latest
    assert sorted(ther)==list(range(4))
    assert all(ther[i]==[count,0,0] for i,count in enumerate(info['actual_nand_issues_by_height']))
    cpu=[p for _,p in sorted(scores)[:10]]
    media=sum(p['media_ps'] for p in per_round)
    assert cpu==answer and latest==media+waits and len(rounds)==len(per_round)
    return dict(**info,first_severe_epoch=epochs[0],per_round_sha256=hashes,rounds=per_round,
                query_media_wait_ps=media,query_wait_ps=waits,query_ready_to_done_ps=latest,
                answer=cpu,logical_pages=len(pages),checked_bytes=len(pages)*PAGE,rd_phys=rd,
                q0_payload_sha256=meta['q0_payload_sha256'],receipt=receipt)


if __name__=='__main__':
    main()
