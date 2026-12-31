"""Frozen 4 KiB reads, independent HostDriver/DeviceDriver functional oracle."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import argparse
import fcntl
import gzip
import json
import subprocess

from fixtures import digest, fixtures, HERE

ROOT=HERE.parents[2]
EXE=ROOT/'build-e038-driver/hbf_detailed_read'
LOCK='/tmp/anns-hbf-e031-cpu.lock'
MAP={'handoff':'handoff', 'accepted':'accepted', 'sense-issue':'sense',
     'sense-media-finish':'media', 'sense-finish':'finish','decode-ready':'decode',
     'egress-ready':'egress', 'response-issue':'response', 'complete':'done'}
CASES=[('port',2,0), ('port',4,1), ('reuse',2,1), ('reuse',3,0), ('edges',4,0),
       ('burst',3,0), ('ties',2,1), ('ties',2,0), ('archived',2,0), ('archived',3,1)]


def command(tr, serial):
    return ['--profile','sk-hynix-3tb','--anns-dlu','1','--preloaded','1','--timed','1',
            '--tr-ps',str(tr*1000000),'--serial-bank',str(serial)]


def check(seq, tr, serial, raw):
    counts=Counter()
    records={i:dict(id=i,page=p,offer=t,sense=0,media=0,finish=0) for i,(p,t) in enumerate(seq,1)}
    attempts, beats, timings, active, busy = {}, Counter(), {}, set(), set()
    core={}
    for row in raw.splitlines():
        event=json.loads(row)
        kind=event['kind']
        counts[kind]+=1
        if kind=='config':
            assert (event['tr_ps'],event['serial_bank'],event['link_rate'],event['port_ids'])==(tr*1000000,serial,192,128)
            assert event['initialized_pages']==event['warmed_pages']==0
            continue
        if kind=='summary':
            assert event['requests']==len(seq) and event['senses']+event['cache_hits']==len(seq)
            assert event['drained'] and event['beats']==64*len(seq) and event['link_busy_ps']==21334*len(seq)
            assert event['peak_port']<=128 and event['peak_accepted']<=128
            summary=event
            continue
        now=event['at_ps']
        if kind=='core':
            ck=event['ch'],event['bus']
            assert event['start_ps']==max(now,core.get(ck,0)) and event['end_ps']==event['start_ps']+32000
            core[ck]=event['end_ps']
            timings[event['ticket']]=core[ck]+2000
            continue
        if kind=='handoff':
            assert event['attempt'] not in attempts
            attempts[event['attempt']]=event['id']
        i=event['id'] if 'id' in event else attempts[event['attempt']]
        rec=records[i]
        p=rec['page']
        x,ch=divmod(p,16)
        die,bank=x%4,x//4%4+4*(x//16%8)
        phys=((x//128)*128+32*die+bank)*16+ch
        if 'ch' in event:
            assert event['ch']==ch
        if kind=='submit':
            assert (event['page'],event['logical_page'],event['not_before_ps'])==(phys,p,rec['offer'])
        if kind in ('handoff','accepted','response'):
            assert event['addr']==phys*4096 and event['bytes']==4096
            slot=ch,event['axi']
            if kind=='handoff':
                assert slot not in busy and now>=rec['offer']
                busy.add(slot)
                rec['axi']=event['axi']
            else:
                assert slot in busy and rec['axi']==event['axi']
            if kind=='response':
                busy.remove(slot)
        if kind in MAP:
            rec[MAP[kind]]=now
        if kind=='sense-issue':
            assert (event['die'],event['bank'],event['block'],event['row'])==(die,bank,x//32768,x//128%256)
            resource=(ch,die,bank%4 if serial else bank)
            assert resource not in active
            active.add(resource)
        if kind=='sense-media-finish':
            assert now-rec['sense']==tr*1000000
        if kind=='sense-finish':
            assert timings.pop(event['ticket'])==now
            active.remove((ch,die,bank%4 if serial else bank))
        if kind=='beat':
            j=event['index']
            assert j==beats[i]
            assert event['token']==phys*64+j+1
            assert now==rec['response']+3000+((j+1)*64000+191)//192
            beats[i]+=1
        if kind=='complete':
            assert beats[i]==64 and now==rec['response']+24334
            assert rec['accepted']==rec['handoff']+23063
            assert rec['decode']<=rec['egress']<=rec['response']
            if rec['sense']:
                assert rec['sense']>=rec['accepted'] and rec['decode']==rec['finish']+100000
            else:
                assert rec['decode']>=rec['accepted']+100100
    assert not active and not timings and not busy
    assert all(counts[k]==len(seq) for k in ('submit','handoff','accepted','decode-ready','egress-ready','complete'))
    assert len(attempts)==len(seq)
    return records,summary


def main(dest, capture):
    if capture:
        dest.mkdir(exist_ok=False)
    rec=json.loads((HERE.parent/'driver/receipt-001.json').read_text())
    for name, val in rec['sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==val, name
    frozen=json.loads((HERE/'fixtures.json').read_text())
    points=fixtures()
    cases=[]
    for name,tr,serial in CASES:
        seq=points[name]
        assert digest(seq)==frozen[name]['sha256']
        path=dest/f'{name}-{tr}-{serial}.jsonl.gz'
        if capture:
            data=''.join(f'{p} 0 64 {t}\n' for p,t in seq).encode()
            with open(LOCK) as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                raw=subprocess.check_output([str(EXE),*command(tr,serial)],input=data,timeout=20)
            with open(path,'xb') as f:
                f.write(gzip.compress(raw,mtime=0))
        raw=gzip.decompress(path.read_bytes())
        records,summary=check(seq,tr,serial,raw)
        cases.append(dict(file=path.name,input_sha256=digest(seq),output_sha256=sha256(raw).hexdigest(),
                          pages=len(records),peak_port=summary['peak_port'],hits=summary['cache_hits'],
                          last_ps=summary['elapsed_ps']))
    print(json.dumps(dict(executable=sha256(EXE.read_bytes()).hexdigest(),cases=cases),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--capture',action='store_true')
    args=parser.parse_args()
    assert __debug__
    main(args.dest,args.capture)
