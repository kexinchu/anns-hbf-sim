"""CPU q0 IVF and graph replay under a one-shot unusable relocation destination."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import util
import json
import os
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PIN = '4a9854f21fa44fc24c8905af0659eabbc5ae8bbd7f17139a1d2ed0168fd910b6'
PAGE = 4096
STRIDE = 64
spec = util.spec_from_file_location('stack_replay',ROOT/'calibration/laion-stack-channels/replay.py')
stack = util.module_from_spec(spec)
spec.loader.exec_module(stack)


def prepare(args, arm):
    root = args.work/arm
    rounds, pages, answer = stack.archive.prepare_input(args.closure,root,arm)
    slots = {p:i for i,p in enumerate(pages)}
    (root/'dense.pages').write_text(''.join(f'{i}\n' for i in range(len(pages))))
    source = json.loads((args.closure/arm/'result.json').read_text())
    query_pair = stack.npy_prefix(args.vectors/'query.npy','<f4',512,4096)
    assert hashlib.sha256(query_pair).hexdigest() == source['queries_sha256']
    query = struct.unpack('<512f',query_pair[:2048])
    truth = list(struct.unpack('<10q',stack.npy_prefix(args.vectors/'truth.npy','<i8',10,80)))
    assert truth == answer and len(pages)==sum(map(len,rounds))
    required = len(range(0,len(pages),STRIDE))
    verification = list(range(0,len(pages),STRIDE))
    commands = ['BEGIN']
    for line in (root/'local.protocol').read_text().splitlines():
        op,*v = line.split()
        if op == 'WAIT':
            commands.append(line)
        if op == 'READ':
            dense = [slots[int(p)//PAGE] for p in v[2::2]]
            assert sorted(dense) == dense
            commands.append('READ bank '+str(len(dense))+' '+ ' '.join(f'{s*PAGE} {PAGE}' for s in dense))
    commands += ['DRAIN','RECOVERY','FTL','POOL','RET','RET-LATE']
    for s in range(0,len(pages),STRIDE):
        commands += [f'MAP {s}',f'MEDIA-MAP {s}']
    commands += ['BEGIN',f'READ bank {len(verification)} '+' '.join(f'{v*PAGE} {PAGE}' for v in verification),
                 'DRAIN','RECOVERY','FTL','POOL','RD-PHYS','WEAR']
    commands += [f'THERM {i}' for i in range(4)] + ['MAP 0','MEDIA-MAP 0','QUIT']
    (root/'query.protocol').write_text('\n'.join(commands)+'\n')
    return rounds, pages, required, verification, answer, query


def run(args, arm, case, prepared):
    rounds, pages, trigger, verification, answer, query = prepared
    root = args.work/arm
    out = root/case
    out.mkdir(parents=True,exist_ok=True)
    args_cmd = [args.server,root/'dense.pages','--ftl',str(trigger),'2','1','2720000','75000000',
                '2000000000','1','--pool','3','--device-spares-per-bank','1','--retention','86400000000000000',
                '85000','1040','--thermal-profile',str(root/'operation.thermal')]
    if case == 'unusable':
        args_cmd += ['--program-fault',str(STRIDE),'unusable','1']
    out.joinpath('argv.json').write_text(json.dumps(list(map(str,args_cmd)))+'\n')
    env = {k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    env.update(HBF_PAYLOAD_IMAGE=str(root/'q0.payload.bin'),HBF_FTL_TRACE=str(out/'events'))
    if not args.reuse:
        with (root/'query.protocol').open() as src,(out/'response').open('w') as dst,(out/'stderr').open('w') as err:
            subprocess.run(args_cmd,stdin=src,stdout=dst,stderr=err,env=env,check=True,timeout=900)
    return check(root,out,case,*prepared)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/rolling_page_server-recovery-4a9854f2')
    parser.add_argument('--expected-sha256',default=PIN)
    parser.add_argument('--closure',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-cuda-physical-verified')
    parser.add_argument('--vectors',type=Path,default=ROOT/'build/laion-ivf/graph-v1')
    parser.add_argument('--work',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-program-recovery-final')
    parser.add_argument('--result',type=Path,default=Path(__file__).with_name('result.json'))
    parser.add_argument('--reuse',action='store_true')
    args=parser.parse_args()
    assert stack.archive.sha(args.server)==args.expected_sha256
    arms=('ivf','graph-exact')
    prepared={a:prepare(args,a) for a in arms}
    for a in arms:
        (args.work/a/'operation.thermal').write_text(
            'layers 4\nambient_mC 70000\ncapacity_nJ_per_K 100000\nvertical_uW_per_K 625000\n'
            'sink_uW_per_K 2500000\nsample_ps 100000000\nsense_pJ 344064\nprogram_pJ 3276800\n'
            'erase_pJ 3000000\nlane_layers 0 2 1 3\nlayer_power_uW 0 0 0 0\n')
    with ThreadPoolExecutor(max_workers=2) as executor:
        runs = {(a,c):executor.submit(run,args,a,c,prepared[a]) for a in arms for c in ('control','unusable')}
        result = {a:{c:runs[a,c].result() for c in ('control','unusable')} for a in arms}
    for arm in arms:
        a,b=result[arm].values()
        for key in ('query_bytes','per_round_sha256','cpu_top10','original_q0_sha256','verification_sha256'):
            assert a[key]==b[key]
    assert stack.archive.sha(args.server)==args.expected_sha256
    args.result.write_text(json.dumps(dict(server_sha256=args.expected_sha256,runs=result),indent=2)+'\n')


def check(root,out,case,rounds,pages,trigger,verification,answer,query):
    payload=(root/'q0.payload.bin').read_bytes()
    assert len(payload) == len(pages)*PAGE and not (out/'stderr').stat().st_size
    slots={p:i for i,p in enumerate(pages)}
    seen, scores, hashes, maps, media, rec, ftl, pool, thermo, rd = {}, [], [], {}, {}, [], [], [], {}, []
    begin=0
    now=query_wait=0
    with (out/'response').open() as src:
        for line in src:
            op,*v=line.split()
            if op=='PAGE':
                addr,size,tick=map(int,v[:3])
                slot,off=divmod(addr,PAGE)
                raw=bytes.fromhex(v[3])
                assert not off and size==PAGE and raw==payload[slot*PAGE:(slot+1)*PAGE] and slot not in seen
                seen[slot]=raw
                if begin==1:
                    for i,vec in enumerate(struct.iter_unpack('<512f',raw)):
                        scores.append((sum((a-b)*(a-b) for a,b in zip(query,vec)),pages[slot]*2+i))
            elif op=='BEGIN':
                begin+=1
                now=int(v[0])
                if begin==2:
                    verification_start=now
            elif op=='READ':
                if begin==1:
                    ordered=[slots[p] for p in rounds[len(hashes)]]
                    query_wait+=int(v[0])-now
                else:
                    ordered=verification
                assert seen.keys()==set(ordered)
                h=hashlib.sha256()
                for slot in ordered:
                    h.update(struct.pack('<Q',pages[slot]))
                    h.update(seen[slot])
                if begin==1:
                    hashes.append(h.hexdigest())
                else:
                    verification_sha=h.hexdigest()
                    verification_end=int(v[0])
                seen.clear()
                now=int(v[0])
            elif op=='WAIT':
                now=int(v[0])
            elif op in ('MAP','MEDIA-MAP'):
                slot,gen,*coord=map(int,v)
                (maps if op=='MAP' else media)[(gen,slot)]=tuple(coord)
            elif op in ('RECOVERY','FTL','POOL','RD-PHYS'):
                {'RECOVERY':rec,'FTL':ftl,'POOL':pool,'RD-PHYS':rd}[op].append(list(map(int,v)))
            elif op=='RET':
                ret=list(map(int,v))
            elif op=='RET-LATE':
                late=list(map(int,v))
            elif op=='THERM':
                thermo[int(v[0])]=list(map(int,v[3:]))
            elif op=='WEAR':
                wear=list(map(int,v))
            elif op in ('READY','DRAIN'):
                pass
            else:
                raise ValueError(op)
    cpu=[k for _,k in sorted(scores)[:10]]
    assert cpu==answer and len(hashes)==len(rounds) and not seen
    bad = case=='unusable'
    for aggregate,maintenance in zip(rec,ftl,strict=True):
        failed,tasks,passes,replay,attempts,copied=aggregate
        assert [failed,tasks,passes,replay] == ([1,1,1,2] if bad else [0,0,0,0])
        assert attempts == copied+replay and copied==maintenance[2] and not maintenance[-1]
    assert all(p[:4]==[64,12,0,12] for p in pool)
    assert ret==[0,0,ftl[0][0],0] and late==[ftl[0][0],0,0]
    assert ftl[1][0]==ftl[0][0]+1 and ftl[1][2]==ftl[0][2]+trigger
    assert all(maps[1,s][:3]+maps[1,s][4:]==media[1,s][:3]+media[1,s][4:] for s in verification)
    assert all(maps[1,s][4]==s//STRIDE for s in verification)
    assert all((maps[1,s]!=media[1,s])==bad for s in verification)
    assert maps[2,0]==media[2,0] and media[2,0]!=media[1,0]
    hidden=media[1,0][:4]
    failed_destination=maps[1,0][:4]
    ledgers=[Counter() for _ in range(4)]
    issues,finishes,readback,failures,post_failure_old=[],[],[],[],[]
    with (out/'events').open() as src:
        for line in src:
            op,*v=line.split()
            if op=='PROGRAM-FAIL':
                failures.append(tuple(map(int,v)))
            elif op=='NAND' and v[0] in ('sense-issue','program-issue','erase-issue','program-finish'):
                action=v[0]; tick,rid,ch,die,bank,block,row=map(int,v[1:])
                coord=(ch,die,bank,block)
                if action!='program-finish':
                    ledgers[die*2+ch][action]+=1
                if coord==hidden and action=='sense-issue' and verification_start<=tick<=verification_end:
                    readback.append(row)
                if coord==hidden and action in ('program-issue','program-finish') and tick<verification_start:
                    (issues if action=='program-issue' else finishes).append((row,tick))
                if bad and failures and tick>failures[-1][2] and coord==failed_destination:
                    post_failure_old.append((action,row,tick))
    assert not post_failure_old
    assert sorted(readback)==list(range(trigger))
    if bad:
        assert len(failures)==1 and failures[0][0]==STRIDE
        ch,die,bank,block=failed_destination
        assert failures[0][1]==((block*256*32+die*16+bank)*2+ch)
        assert [p for p,t in issues if t>failures[0][2]]==list(range(trigger))
        assert [p for p,t in finishes if t>failures[0][2]]==list(range(trigger))
    else:
        assert not failures
    assert {layer:[row[k] for k in ('sense-issue','program-issue','erase-issue')] for layer,row in enumerate(ledgers)}==thermo
    assert sum(x['program-issue'] for x in ledgers)==rec[1][4]
    assert sum(x['erase-issue'] for x in ledgers)==ftl[1][3]
    assert sum(x['sense-issue'] for x in ledgers)==rd[0][2]
    return dict(FTL_before_and_after_extra_read=ftl,RECOVERY_before_and_after_extra_read=rec,
                pool_snapshots=pool,retention_notices_commits=ret,retention_late=late,thermal_issues_by_height=thermo,
                wear_including_initialization=wear,threshold=trigger,verified_raw_slot_to_corpus_sha256=stack.archive.sha(root/'corpus.pages'),
                failing_source_slot=STRIDE,failing_original_corpus_page=pages[STRIDE],fail_events=failures,
                old_destination_host=failed_destination,media_on_publish=hidden,media_after_next_migration=media[2,0][:4],
                query_bytes=len(pages)*PAGE,query_media_ps=query_wait,query_rounds=len(rounds),
                original_q0_sha256=stack.archive.sha(root/'q0.payload.bin'),per_round_sha256=hashes,cpu_top10=cpu,
                verification_sha256=verification_sha,post_publication_verified_sensed_rows=sorted(readback),
                trace_sha256=stack.archive.sha(out/'events'))


if __name__ == '__main__':
    main()
