"""Cross-check single-page retention maintenance in the independent Slug EQ3/MQSim backend and the local host-block FTL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REV="696cc8418e2d2375cdfd249ca5833dfd97e1e0f2"
PIN="be03529181fca4778ea147a24798ca031fad12642e846847c2929d36241d9b29"
DAY=86_400_000_000_000_000
GAP=1_000_000_000  # ps before local retention is logically due
LEAD=2_000_000_000
PAGE=4096


def sha(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp,"sha256").hexdigest()


def native(args,exe,profile,tprog,ppb,fail):
    cmd=[str(exe),str(profile),str(tprog),str(ppb),str(int(fail))]
    out=subprocess.run(cmd,cwd=args.work,text=True,capture_output=True,timeout=60,check=True)
    records={}
    reads=[]
    for row in out.stdout.splitlines():
        op,*v=row.split()
        if op=="R":
            rid,page,start,end,status=map(int,v)
            assert status==1
            reads.append([rid,page,end-start,status])
        elif op=="J":
            rid,status,ver,nextver,publish,retire,erase,queue,start,end,*ids=map(int,v)
            records[rid]=dict(status_code=status,source_version=ver,version_field_after=nextver,
                committed=bool(publish),retired=bool(retire),reclaimed=bool(erase),duration_ns=end-start,
                enqueue_ns=queue,start_ns=start,end_ns=end,transactions=ids,events=[])
        elif op=="E":
            rid=int(v[0]); state=v[1]; t,tx,srcb,srcp,destb,destp=map(int,v[2:])
            rec=records[rid]
            rec['events'].append(dict(state=state,offset_ns=t-rec['start_ns'],transaction=tx,source=[srcb,srcp],destination=[destb,destp]))
        else:
            raise ValueError(row)
    committed=records[101]
    states=[e['state'] for e in committed['events']]
    assert states[:6]==['Due','Queued','Read','ProgramDest','Commit','RetireOld'] and states[-1]=='Done'
    if ppb==1:
        assert committed['reclaimed'] and 'ReclaimErase' in states and len(committed['transactions'])==3
    else:
        assert not committed['reclaimed'] and 'ReclaimErase' not in states and len(committed['transactions'])==2
    at={e['state']:e['offset_ns'] for e in committed['events']}
    dest=next(e['destination'] for e in committed['events'] if e['state']=='Commit')
    assert next(e['source'] for e in records[102]['events'] if e['state']=='Read')==dest
    if fail:
        f=records[100]
        assert not f['committed'] and not f['retired'] and not f['reclaimed'] and len(f['transactions'])==2
        assert not {'Commit','RetireOld','ReclaimErase'}&{e['state'] for e in f['events']}
        assert f['events'][-1]['state']=='Failed'
        old=next(e['source'] for e in f['events'] if e['state']=='Read')
        assert old==next(e['source'] for e in committed['events'] if e['state']=='Read')
    return dict(tprog_ns=tprog,physical_pages_per_block=ppb,inject_first_program=fail,
                successful_foreground_reads=reads,maintenance=records,
                read_to_program_ns=at['ProgramDest']-at['Read'],program_to_publication_ns=at['Commit']-at['ProgramDest'],
                publication_ns=at['Commit'],publication_to_done_ns=at['Done']-at['Commit'])


def local_once(args,d,tprog,fail,commands):
    argv=[args.server,d/'pages','--ftl','0','1','1','2720000',str(tprog*1000),'200000000','1',
          '--host-channels','1','--pool','1','--device-spares-per-bank','1','--retention',str(DAY),'85000','0',
          '--retention-lead',str(LEAD),'--retention-history',d/'history']
    if fail:
        argv+=['--program-fault','0','reusable','1']
    env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    env.update(HBF_FTL_TRACE=str(d/'trace'),HBF_PAYLOAD_IMAGE=str(d/'payload'))
    result=subprocess.run(argv,input='\n'.join(commands)+'\n',cwd=d,text=True,capture_output=True,env=env,check=True,timeout=30)
    return [r.split() for r in result.stdout.splitlines()], [r.split() for r in (d/'trace').read_text().splitlines()]


def do_local(args,tprog,fail,payload,warm=False):
    d=args.work/f'local-{tprog}-{int(fail)}-warm{int(warm)}'
    d.mkdir(exist_ok=True)
    (d/'pages').write_text('0\n4096\n')
    (d/'payload').write_bytes(b''.join(payload.values()))
    (d/'history').write_text(f'0 {DAY-LEAD-GAP}\n')
    read0="READ rolling 1 0 4096"
    read_other=f"READ rolling 1 {4096*4096} 4096"
    prefix=['BEGIN','MEDIA-MAP 0','POOL']+([read0] if warm else [])+[read_other]
    suffix=['DRAIN','MEDIA-MAP 0','POOL','RECOVERY','FTL','RET','RD-PHYS',read0,'QUIT']
    rows,trace=local_once(args,d,tprog,fail,prefix+['WAIT 2000000000']+suffix)
    base_time=int([r for r in rows if r[0]=='READ'][int(warm)][1])
    before=int(next(r[3] for r in trace if r[0]=='START'))
    published=int(next(r[3] for r in trace if r[0]=='COMMIT'))
    fail_at=int(next(r[3] for r in trace if r[0]=='PROGRAM-FAIL')) if fail else None
    witness=(fail_at+1 if fail else (before+published)//2)
    assert base_time<witness<published
    # Observe the authoritative map while the first failure is already known and
    # before the retry publishes. Submit an ordinary read during that same window.
    rows,trace=local_once(args,d,tprog,fail,prefix+[f'WAIT {witness-base_time-1}','MEDIA-MAP 0','POOL',read0]+suffix)
    actual_pages=[]
    for r in rows:
        if r[0]=='PAGE':
            page=int(r[1])//PAGE
            assert int(r[2])==PAGE and bytes.fromhex(r[4])==payload[page]
            actual_pages.append((page,int(r[3])))
    assert [p for p,t in actual_pages]==(([0] if warm else [])+[4096,0,0])
    maps=[list(map(int,r[1:])) for r in rows if r[0]=='MEDIA-MAP']
    assert len(maps)==3 and maps[0]==maps[1] and maps[0][1]==0 and maps[2][1]==1 and maps[2][2:]!=maps[0][2:]
    pools=[list(map(int,r[1:5])) for r in rows if r[0]=='POOL']
    assert pools==[[2,1,0,1],[2,0,1,1],[2,1,0,1]]
    ts={k:[int(r[3]) for r in trace if r[0]==k] for k in ['RET-DUE','START','COMMIT','PROGRAM-FAIL']}
    assert ts['RET-DUE']==ts['START']==[GAP] and ts['COMMIT']==[published] and ts['PROGRAM-FAIL']==([fail_at] if fail else [])
    assert actual_pages[-2][1]>=published
    meta={r[0]:list(map(int,r[1:])) for r in rows if r[0] in ('FTL','RET','RECOVERY','RD-PHYS')}
    assert meta['RET']==[1,1,0,0] and meta['FTL'][:4]==[1,1,1,1+int(fail)],meta
    assert meta['RECOVERY'][0]==int(fail)
    # Count all physical commands in the autonomous migration window (the later
    # demand read for the same die is queued and cannot issue before publication).
    facts=[]
    for r in trace:
        if r[0]=='NAND' and r[1] in ('sense-issue','sense-finish','program-issue','program-finish','erase-issue','erase-finish'):
            t=int(r[2])
            if GAP<=t<=published:
                facts.append(dict(action=r[1],offset_ps=t-GAP,request=int(r[3]),physical=list(map(int,r[4:9]))))
    ps=[e for e in facts if e['action']=='program-issue']
    es=[e for e in facts if e['action']=='erase-issue']
    sense=[e for e in facts if e['action']=='sense-issue']
    assert len(sense)==int(not warm) and len(ps)==1+int(fail) and len(es)==1+int(fail)
    assert all(e['physical']==maps[0][2:] for e in sense) and ps[-1]['physical']==maps[2][2:]
    assert all(e['physical']==maps[2][2:] for e in es)
    return dict(tprog_ns=tprog,inject_first_program=fail,source_pre_read=warm,source_and_destination_programmed_prefix_pages=1,
        array_physical_pages_per_block=256,start_ps=GAP,publication_offset_ps=published-GAP,
        media_map_before_during_after=maps,pool_before_during_after=pools,observed_generation0_at_offset_ps=witness-GAP,
        failure_offset_ps=fail_at-GAP if fail else None,reads_page_and_ready_ps=actual_pages,
        read_submitted_during_migration_ready_after_publication_ps=actual_pages[-2][1]-published,
        successful_reads_byte_verified=len(actual_pages),physical_events=facts,ftl_and_recovery=meta,
        last_program_issue_to_publication_ps=published-GAP-ps[-1]['offset_ps'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/ftl-extended/release/rolling_page_server')
    p.add_argument('--reference',type=Path,default=ROOT/'build/hbf-ftl-audit/slug-reference')
    p.add_argument('--work',type=Path,default=ROOT/'build/hbf-ftl-audit/slug-hbf-maintenance')
    p.add_argument('--sift-payload',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-1m-check/full.payload')
    p.add_argument('--out',type=Path,default=HERE/'comparison.json')
    args=p.parse_args()
    args.work=args.work.resolve(); args.work.mkdir(parents=True,exist_ok=True)
    src=args.reference/f'HBFSim-{REV}'; backend=src/'experiments/eq3_maintenance/backend'
    libs=[args.reference/'eq3-build/lib'/f'lib{n}.a' for n in ('hbfsim_eq3_maint_adapter','mqsim_eq3_maint')]
    exe=args.work/'native'; profile=src/'configs/profiles/nominal.json'
    subprocess.run(['c++','-O2','-std=c++20','-I'+str(backend/'include'),'-I'+str(src/'include'),
                    HERE/'native.cpp',*libs,'-o',exe],check=True)
    assert sha(args.server)==PIN
    with args.sift_payload.open('rb') as f:
        payload={}
        for page in [0,4096]:
            f.seek(page*PAGE); payload[page]=f.read(PAGE)
            assert len(payload[page])==PAGE
    assert len(set(payload.values()))==2
    actual_data_sha=sha(args.sift_payload)
    assert actual_data_sha=='ac8e11ed111b09e882bcf0ef1a77ebdd36c89f495bce8fd596603f69c35148e6'
    upstream={}; local={}
    for tp in [20000,80000]:
        for fail in [False,True]:
            for ppb in [1,256]:
                upstream[f'{tp}-{ppb}-{int(fail)}']=native(args,exe,profile,tp,ppb,fail)
            local[f'{tp}-{int(fail)}']=do_local(args,tp,fail,payload)
    slopes={}
    for fail in [0,1]:
        for ppb in [1,256]:
            lo,hi=(upstream[f'{t}-{ppb}-{fail}'] for t in [20000,80000])
            dif=[hi[k]-lo[k] for k in ('read_to_program_ns','program_to_publication_ns','publication_ns','publication_to_done_ns')]
            assert dif==[0,60000,60000,0]
            failed_job_delta=(hi['maintenance'][100]['duration_ns']-lo['maintenance'][100]['duration_ns']) if fail else 0
            assert failed_job_delta==fail*60000
            slopes[f'eq3-{ppb}-{fail}']={'successful_job_stage_delta_ns':dif,
                'failed_job_plus_retry_to_publication_delta_ns':dif[2]+failed_job_delta}
        lo,hi=(local[f'{t}-{fail}'] for t in [20000,80000])
        delta_pub=hi['publication_offset_ps']-lo['publication_offset_ps']
        delta_program=hi['last_program_issue_to_publication_ps']-lo['last_program_issue_to_publication_ps']
        assert delta_pub==60000000*(1+fail) and delta_program==60000000
        slopes[f'local-{fail}']={'publication_delta_ns':delta_pub/1000,'last_program_to_publication_delta_ns':delta_program/1000}
    assert sha(args.server)==PIN
    out=dict(upstream_revision=REV,native_test_sha256=sha(backend/'tests/maintenance_backend_tests.cpp'),
        native_adapter_sha256=sha(backend/'src/mqsim_online_maintenance.cpp'),native_profile_sha256=sha(profile),
        linked_static_libs_sha256={lib.name:sha(lib) for lib in libs},local_server_sha256=PIN,
        sift_payload_sha256=actual_data_sha,sift_page_sha256={p:hashlib.sha256(data).hexdigest() for p,data in payload.items()},
        core_timing_ns={'read':2720,'program':[20000,80000],'erase':200000},eq3=upstream,local=local,
        local_warm_controls={str(fail):do_local(args,20000,fail,payload,warm=True) for fail in (False,True)},
        sensitivities=slopes,eq3_sensitivity_array_order=['read_to_program','program_to_publication','publication','publication_to_done'])
    args.out.write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
