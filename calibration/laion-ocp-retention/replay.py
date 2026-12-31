"""Bounded original-address LAION q0 replay for OCP full block and sparse-prefix retention."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'laion-retention-transient'))
from replay import prepare, sha, BLOCK_HEIGHT, ENERGY_PJ, height, NOTICE, LEAD, DAY

PIN='215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80'
BACKING='582909c8a3d0e2771a9b3dcf8e68edb555fd1e1a5203c2e7d85c35e8827d93eb'
PAGE=4096; STRIDE=128; R3=256; N=500000; MS=10**9
STEP=125000000
LIMIT={'ivf':32*MS,'graph-exact':90*MS}
THRESH={'ivf':3,'graph-exact':5}
# (OCP same-address full-block replay, notice lead at 85 C, extra remaining age budget at READY)
CASES={'ivf':{'prefix-original':(False,LEAD,0),'r3-original':(True,LEAD,0),'prefix-19':(False,19*MS,0),'prefix-1':(False,1*MS,0),'r3-1':(True,MS,0),'r3-12':(True,12*MS,0),
              'r3-16':(True,16*MS,0),'r3-19':(True,19*MS,0),'prefix-feasible':(False,29*MS,10*MS),'r3-feasible':(True,29*MS,10*MS)},
       'graph-exact':{'prefix-original':(False,LEAD,0),'r3-original':(True,LEAD,0),
                      'r3-early':(True,1700000000,0),'prefix-extended':(False,22*MS,24*MS),
                      'r3-extended':(True,22*MS,24*MS),'prefix-feasible':(False,32*MS,34*MS),'r3-feasible':(True,32*MS,34*MS)}}
PUBLISHED={'ivf':(163874,295011,491632),
           'graph-exact':(131117,295011,327710,327717,360487,393238,393333,458784,491632)}
PROFILE=('layers 8 ambient_mC 85000 capacity_nJ_per_K 1000 vertical_uW_per_K 10000 '
         'sink_uW_per_K 10000 sample_ps 125000000 sense_pJ 10000 program_pJ 100000 erase_pJ 200000 '
         'lane_layers 0 2 4 6 1 3 5 7 layer_power_uW 0 0 0 0 0 0 0 20000\n')


def block(page):return page-(page//STRIDE%R3)*STRIDE


def provider(raw,p):
    if p<N:return raw[p].tobytes()
    return hashlib.shake_256(f'laion-r3-tail-v1/{p}'.encode()).digest(PAGE)


def setup(args,arm,corpus):
    rounds,pages,answer,query=prepare(args,arm)
    assert (len(rounds),len(pages))==((1,256) if arm=='ivf' else (24,1936))
    root=args.work/arm; bases=sorted({block(p) for p in pages})
    assert b''.join(provider(corpus,p) for p in pages)==(root/'q0.payload.bin').read_bytes()
    nreal=nextra=0; mirrors={}
    full=root/'full'
    generate=not (root/'image.json').exists() or not full.exists()
    with (full.open('wb') if generate else open(os.devnull,'wb')) as outf:
        for b in bases:
            h=hashlib.sha256()
            for row in range(R3):
                p=b+row*STRIDE; buf=provider(corpus,p); h.update(buf); outf.write(buf)
                nreal+=p<N; nextra+=p>=N
            mirrors[b]=h.hexdigest()
    assert full.stat().st_size==len(bases)*R3*PAGE
    image=dict(host_sha256=sha(full),source_blocks_sha256=mirrors,listed_input_sha256=sha(root/'q0.payload.bin'),
               represented_blocks=len(bases),real_pages=nreal,explicit_generated_tail_pages=nextra,image_bytes=full.stat().st_size)
    if not generate:
        assert json.loads((root/'image.json').read_text())==json.loads(json.dumps(image))
    else:(root/'image.json').write_text(json.dumps(image)+'\n')
    (root/'thermal').write_text(PROFILE)
    return rounds,pages,answer,query,image


def run(args,arm,tag,fixture,corpus):
    strict,lead,extra=CASES[arm][tag]; end=LIMIT[arm]
    root=args.work/arm; dest=root/tag;dest.mkdir(exist_ok=True)
    hist=dest/'history'; hist.write_text(''.join(f'{b} {DAY-LEAD-NOTICE[arm][h]-extra}\n' for b,h in BLOCK_HEIGHT.items()))
    cmd=[args.server,root/'corpus.pages','--ftl',THRESH[arm],4,1,2720000,20000000,100000000,1,
         '--host-channels',2,'--ocp-single-stack','--pool',3,'--retention',DAY,85000,1040,'--retention-lead',lead,
         '--retention-history',hist,'--thermal-profile',root/'thermal','--retention-thermal','bounded']
    if strict:cmd+=['--ocp-block-replay',root/'full']
    env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    env.update(HBF_PAYLOAD_IMAGE=str(root/'q0.payload.bin'),HBF_FTL_TRACE=str(dest/'trace'))
    rounds,pages,answer,query,image=fixture
    before=(root/'local.protocol').read_text().splitlines()
    ops=before[before.index('BEGIN')+1:before.index('RD-PHYS')]
    checked={}; checkpoints=[]; now=0; next_checkpoint=MS; phase=0; stage=[]; returned={}
    with (dest/'stderr').open('w') as err, (dest/'commands').open('w') as sent, (dest/'responses').open('w') as responses:
        proc=subprocess.Popen(list(map(str,cmd)),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                              env=env,text=True,bufsize=1)
        def request(command,ack=None):
            print(command,file=sent,flush=True); print(command,file=proc.stdin,flush=True)
            token=ack or command.split()[0]; rows=[]
            while True:
                line=proc.stdout.readline()
                if not line: raise RuntimeError(f'{arm}:{tag}: {command[:40]}: {(dest/"stderr").read_text()}')
                row=line.split()
                if row[0]=='ASYNC-PAGE':
                    group,addr,num,ready=map(int,row[1:5]); pid=addr//PAGE; buf=bytes.fromhex(row[5])
                    assert addr%PAGE==0 and num==len(buf)==PAGE and buf==provider(corpus,pid)
                    assert pid not in checked.setdefault(group,{})
                    checked[group][pid]=ready
                    if group<9000:returned[pid]=buf
                    print('PAGE-SHA',group,pid,ready,hashlib.sha256(buf).hexdigest(),file=responses)
                else:print(line,end='',file=responses)
                if row[0]==token:return row
                assert row[0]=='ASYNC-PAGE',row[:6]
        def snapshot(tick):
            ret=list(map(int,request('RET')[1:])); late=list(map(int,request('RET-LATE')[1:]))
            ftl=list(map(int,request('FTL')[1:]))
            maps=[int(request(f'MAP {p}')[2]) for p in (295139,492528)]
            checkpoints.append(dict(time=tick,ret=ret,late=late,ftl=ftl,generation_h7_h6=maps))
        def advance(target):
            nonlocal now,next_checkpoint
            while now<target:
                stop=min(target,next_checkpoint)
                assert int(request(f'WAIT {stop-now-1}')[1])==stop
                now=stop
                if now==next_checkpoint:
                    snapshot(now);next_checkpoint+=MS
        def offer(group,ids,hard,choose_checkpoints):
            nonlocal now,next_checkpoint
            request(f'OFFER {group} {len(ids)} '+' '.join(f'{p*PAGE} {PAGE}' for p in ids))
            while len(checked.get(group,{}))<len(ids):
                assert now<hard,(arm,tag,'observation horizon',group,len(checked.get(group,{})),len(ids))
                limit=min(hard,next_checkpoint) if choose_checkpoints else hard
                now=int(request(f'POLL {limit}')[1])
                if choose_checkpoints and now==next_checkpoint:
                    snapshot(now); next_checkpoint+=MS
            assert set(checked[group])==set(ids)
        try:
            ready=proc.stdout.readline(); assert ready.startswith('READY '),ready
            print(ready,end='',file=responses);request('BEGIN')
            for op in ops:
                if op.startswith('WAIT'):
                    target=now+int(op.split()[1])+1
                    assert target<=end
                    advance(target)
                elif op.startswith('READ'):
                    ids=rounds[phase]
                    assert [int(a)//PAGE for a in op.split()[3::2]]==ids
                    first=now;offer(100+phase,ids,end,True);stage.append([first,now]);phase+=1
                else:raise ValueError(op)
            query_done=now;advance(end)
            rd=list(map(int,request('RD-PHYS')[1:])); temp=[request(f'THERM {h}')[1:] for h in range(8)]
            # Read back every rewritten R3 row, or every exported source page
            # in each committed block in the sparse-prefix control.
            # This post-query exercise can itself retrigger the synthetic low threshold.
            proof=[b+r*STRIDE for b in PUBLISHED[arm] for r in range(R3)] if strict else [p for p in pages if block(p) in PUBLISHED[arm]]
            offer(9000,proof,end+5000*MS,False)
            proc.stdin.write('QUIT\n');proc.stdin.flush();assert proc.wait(timeout=60)==0
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
    ordered=[];scores=[]
    for group,ids in enumerate(rounds):
        h=hashlib.sha256()
        for pid in ids:
            raw=returned[pid]; h.update(struct.pack('<Q',pid));h.update(raw)
            for i,v in enumerate(np.frombuffer(raw,'<f4').reshape(2,512)):
                scores.append((float(np.sum((v-query)**2)),2*pid+i))
        ordered.append(h.hexdigest())
    top=[i for _,i in sorted(scores)[:10]]
    assert top==answer and len(scores)==len(pages)*2
    rec=dict(server_sha256=sha(args.server),source_sha256=image['host_sha256'],cmd=list(map(str,cmd)),
        history_sha256=sha(hist),thermal_sha256=sha(root/'thermal'),protocol_sha256=sha(dest/'commands'),
        trace_sha256=sha(dest/'trace'),responses_sha256=sha(dest/'responses'),stage=stage,query_done=query_done,
        stage_sha256=ordered,top10=top,query_bytes=len(pages)*PAGE,post_verified=len(proof),post_finish_ps=now,
        post_page_sha256_in_offered_order=hashlib.sha256(b"".join(hashlib.sha256(provider(corpus,p)).digest() for p in proof)).hexdigest(),
        checkpoints=checkpoints,rd=rd,temp=temp)
    assert rec['server_sha256']==PIN and not (dest/'stderr').stat().st_size
    (dest/'receipt.json').write_text(json.dumps(rec)+'\n')
    print(arm,tag,'done',query_done,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-ocp-retention/rolling_page_server-21595956')
    p.add_argument('--work',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-ocp-retention/paired-v2')
    p.add_argument('--backing',type=Path,default=ROOT/'build/hbf-ftl-audit/query-open-scratch/full.payload')
    p.add_argument('--vectors',type=Path,default=ROOT/'build/laion-ivf/graph-v1')
    p.add_argument('--closure',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-cuda-physical-verified')
    p.add_argument('--reuse',action='store_true');p.add_argument('--simulate-only',action='store_true')
    p.add_argument('--jobs',type=int,default=1);p.add_argument('--arm',choices=list(CASES));p.add_argument('--tag')
    p.add_argument('--feasible-only',action='store_true')
    p.add_argument('--out',type=Path,default=HERE/'comparison.json')
    a=p.parse_args(); assert sha(a.server)==PIN and sha(a.backing)==BACKING
    arms=[a.arm] if a.arm else list(CASES)
    corpus=np.memmap(a.backing,dtype=np.uint8,mode='r',shape=(N,PAGE))
    fixtures={arm:setup(a,arm,corpus) for arm in arms}
    entries=[(arm,tag) for arm in arms for tag in CASES[arm] if a.tag is None or a.tag==tag]
    if a.feasible_only:entries=[v for v in entries if v[1].endswith('-feasible')]
    assert entries
    if not a.reuse:
        with ThreadPoolExecutor(a.jobs) as ex:list(ex.map(lambda v:run(a,*v,fixtures[v[0]],corpus),entries))
    if not a.simulate_only:
        from audit import audit
        report={"server_sha256":PIN,"backing_sha256":BACKING,"cases":{},"images":{}}
        heat={}
        for arm,tag in entries:
            report['cases'].setdefault(arm,{})[tag]=audit(a,arm,tag,fixtures[arm],CASES[arm][tag],PUBLISHED[arm],LIMIT[arm])
            heat.setdefault(arm,{})[tag]=report['cases'][arm][tag].pop('trace_pulses')
            image=fixtures[arm][-1]
            report['images'][arm]={k:v for k,v in image.items() if k!='source_blocks_sha256'}
            report['images'][arm]['manifest_sha256']=sha(a.work/arm/'image.json')
            report['images'][arm]['refreshed_block_input_sha256']={b:image['source_blocks_sha256'][b] for b in PUBLISHED[arm]}
        archive=a.out.with_name('heat-events.json.gz') if a.out==HERE/'comparison.json' else a.out.with_suffix('.heat.json.gz')
        archive.write_bytes(gzip.compress(json.dumps(heat,separators=(',',':')).encode(),mtime=0))
        report['heat_event_archive_sha256']=sha(archive)
        for arm,suite in report['cases'].items():
            for tag,case in suite.items():
                assert case['top10']==next(iter(suite.values()))['top10']
                assert case['per_round_sha256']==next(iter(suite.values()))['per_round_sha256']
            old='r3-19' if arm=='ivf' else 'r3-extended'
            for tag in (old,old.replace('r3','prefix')):
                new=tag.split('-')[0]+'-feasible'
                if tag in suite and new in suite:
                    assert heat[arm][tag]==heat[arm][new]
                    assert suite[tag]['per_round_media_wait_ps']==suite[new]['per_round_media_wait_ps']
                    assert suite[tag]['ret_late'][0]==suite[new]['ret_late'][0]
                    assert suite[new]['independent_continuous_late_count']==0
        a.out.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
