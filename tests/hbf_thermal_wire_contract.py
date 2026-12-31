"""Verify thermal backpressure at Host local command handoff, with and without replay."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE = 4096
SHORT_TIMEOUT = 8_000_000
LONG_TIMEOUT = 400_000_000
CASES = {
    'fragment_cools': (PAGE,False,False,LONG_TIMEOUT),
    'fragment_timeout': (PAGE,False,True,SHORT_TIMEOUT),
    'accepted_only': (64,False,True,1_000),
    'replay_cools': (64,True,False,LONG_TIMEOUT),
    'replay_timeout': (64,True,False,SHORT_TIMEOUT),
}


def run(server, root, name, case):
    length, fault, steady_heat, timeout = case
    folder=root/name
    folder.mkdir()
    source=hashlib.shake_256(b'wire-gate-contract').digest(PAGE)
    (folder/'pages').write_text('0\n')
    (folder/'payload').write_bytes(source)
    profile=folder/'thermal'
    profile.write_text('layers 1 ambient_mC 75000 capacity_nJ_per_K 1000 vertical_uW_per_K 1000 '
                       'sink_uW_per_K 10000 sample_ps 10000 '
                       f'sense_pJ {0 if fault else 24_000_000} program_pJ {24_000_000 if fault else 0} '
                       f'erase_pJ 0 lane_layers 0 0 layer_power_uW {240_000 if steady_heat else 0}\n')
    command=[str(server),str(folder/'pages'),'--ftl',str(int(fault)),'1','1','4000000','20000000','100000000','1',
             '--pool','1','--retention','86400000000000000','85000','0','--thermal-profile',str(profile),
             '--thermal-io','80000','85000','95000','130000','50000',str(timeout)]
    if fault:
        command.extend(['--program-fault','0','reusable','1'])
    env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    result=subprocess.run(command,text=True,input=f'BEGIN\nREAD rolling 1 0 {length}\nDRAIN\nRECOVERY\nTHERM-IO\nQUIT\n',
                          capture_output=True,timeout=12,env={**env,'HBF_PAYLOAD_IMAGE':str(folder/'payload'),
                                                            'HBF_FTL_TRACE':str(folder/'events')})
    rows=[x.split() for x in result.stdout.splitlines()]
    for row in rows:
        if row[0]=='PAGE':
            assert row[1:3]==['0',str(length)] and bytes.fromhex(row[4])==source[:length]
    return result,[x.split() for x in (folder/'events').read_text().splitlines()],rows


def check(case_name, root, server, evidence):
    spec=CASES[case_name]
    _,fault,_,timeout=spec
    result,rows,stdout=run(server,root,case_name,spec)
    times=lambda tag: [int(r[1]) for r in rows if r[0]==tag]
    failed=case_name.endswith('timeout')
    assert (result.returncode!=0)==failed,result.stderr
    assert not failed or 'thermal admission timeout: severe mode still holds a local command' in result.stderr
    phases=[(int(r[1]),r[2],r[3]) for r in rows if r[0]=='THERM-MODE']
    trip=next(t for t,_,mode in phases if mode=='Severe')
    cool=next((t for t,prior,_ in phases if prior=='Severe'),None)
    wire=[dict(t=int(r[1]),action=r[2],command=int(r[3]),unit=int(r[4]),channel=int(r[5]),
               kind=r[6],op=r[7],size=int(r[8]),replay_pass=int(r[9])) for r in rows if r[0]=='WIRE']
    handoffs={r['command']:r for r in wire if r['action']=='handoff'}
    live_mode='Normal'
    for r in rows:
        if r[0]=='THERM-MODE':
            assert live_mode==r[2]
            live_mode=r[3]
        if r[0]=='WIRE' and r[2]=='handoff':
            assert live_mode in ('Normal','Light')
    accepted_before={r['command'] for r in wire if r['action']=='accepted' and r['t']<trip}
    severe_responses=[r for r in wire if r['action']=='response' and r['t']>=trip and (cool is None or r['t']<cool)]
    assert severe_responses and all(handoffs[r['command']]['t']<trip for r in severe_responses)
    assert any(r['command'] in accepted_before for r in severe_responses)
    held=[r for r in wire if r['action']=='held']
    page_results=[r for r in stdout if r[0]=='PAGE']
    if case_name=='accepted_only':
        assert not held and not times('WIRE-TIMEOUT') and cool is None
        assert len(page_results)==len(handoffs)==1 and int(page_results[0][3])>trip+timeout
    else:
        first=held[0]
        assert first['kind']==('replay' if fault else 'ordinary') and first['size']==(PAGE if fault else 64)
        assert first['t']>=trip
        if fault:
            failures=[int(r[3]) for r in rows if r[0]=='PROGRAM-FAIL']
            assert len(failures)==1 and trip<failures[0]<=first['t'] and first['replay_pass']==1
        if failed:
            assert cool is None and times('WIRE-TIMEOUT')==[first['t']+timeout]
            assert not any(r['unit']==first['unit'] for r in handoffs.values())
            assert not any(r[0]=='DRAIN' for r in stdout)
        else:
            assert cool is not None
            resumed=[r for r in handoffs.values() if r['unit']==first['unit']]
            assert len(resumed)==1 and resumed[0]['t']>=cool
            assert len(page_results)==1 and any(r[0]=='DRAIN' for r in stdout)
            if fault:
                assert [list(map(int,r[1:])) for r in stdout if r[0]=='RECOVERY']==[[1,1,1,1,2,1]]
            else:
                assert len(handoffs)==PAGE//64
    if evidence:
        out=evidence/(case_name+'.events.gz')
        with out.open('wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as kept:
            kept.write((root/case_name/'events').read_bytes())
    return dict(trip_ps=trip,cool_ps=cool,wire_timeout_ps=times('WIRE-TIMEOUT'),
                first_held=held[0] if held else None,
                accepted_before_trip_responded_while_severe=sum(r['command'] in accepted_before for r in severe_responses),
                pretrip_handoffs_responded_while_severe=len(severe_responses),total_handoffs=len(handoffs),
                posttrip_replay_commands=[r for r in handoffs.values() if r['kind']=='replay'],
                program_fault_ps=[int(r[3]) for r in rows if r[0]=='PROGRAM-FAIL'],terminal_error=result.stderr.strip(),
                verify_payload_returns=len(page_results),phases=phases)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('server',type=Path)
    p.add_argument('--evidence',type=Path)
    p.add_argument('--prior-server',type=Path)
    args=p.parse_args()
    if args.evidence:
        args.evidence.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        cases={name:check(name,root,args.server.resolve(),args.evidence) for name in CASES}
        edge=cases['fragment_cools']['cool_ps']-cases['fragment_cools']['first_held']['t']
        for adjust in (-1,0):
            case=(PAGE,False,False,edge+adjust)
            proc,rows,stdout=run(args.server.resolve(),root,f'wire-limit{adjust}',case)
            assert (proc.returncode!=0)==(adjust==-1)
            if adjust==-1:
                assert [int(r[1]) for r in rows if r[0]=='WIRE-TIMEOUT']==[cases['fragment_cools']['cool_ps']-1]
            else:
                assert any(r[0]=='DRAIN' for r in stdout) and not any(r[0]=='WIRE-TIMEOUT' for r in rows)
        report=dict(server_sha256=hashlib.sha256(args.server.read_bytes()).hexdigest(),cases=cases,
                    minimum_fragment_timeout_to_resume_ps=edge)
        if args.prior_server:
            prior={}
            for name in ('fragment_timeout','replay_timeout'):
                proc,rows,stdout=run(args.prior_server.resolve(),root,'prior_'+name,CASES[name])
                assert proc.returncode==0 and any(r[0]=='DRAIN' for r in stdout)
                prior[name]={'drained':True,'final_thermal_mode':next(r[1] for r in stdout if r[0]=='THERM-IO'),
                             'read_ps':next(int(r[1]) for r in stdout if r[0]=='READ')}
            report.update(prior_server_sha256=hashlib.sha256(args.prior_server.read_bytes()).hexdigest(),prior=prior)
    if args.evidence:
        (args.evidence/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS fragment and recovery command holds, cooling, severe timeout and accepted command progress')


if __name__=='__main__':
    main()
