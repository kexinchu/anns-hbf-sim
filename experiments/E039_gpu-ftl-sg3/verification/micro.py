"""Tiny E039 protocol tests, no performance timing. Writes only below verification."""
import argparse
import csv
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT/'experiments/E038_anns-sg3-replay/results/input-001/raw'
G = 524288


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def call(args, lines=None, reject=False):
    r=subprocess.run(args,input=lines,capture_output=True,text=True,timeout=20)
    assert r.returncode==(1 if reject else 0),(args,r.returncode,r.stderr[:500])
    return (r.stderr.strip() if reject else r.stdout)


def check(f,exe,words,strict,tr):
    name=f'{"bank" if strict else "plane"}-{tr}'
    run=f/name
    call([exe[0],'--gpu-sq',f,'0',str(tr),str(strict),run,str(len(words))])
    with (run/'trace.csv').open() as h:
        traces={int(r['id']):{k:int(v) for k,v in r.items()} for r in csv.DictReader(h)}
    assert len(traces)==len(words)
    pages=[(loc//64)*16+(tag&15) for loc,_,tag,_ in words]
    t=int(next(csv.DictReader((f/'fees.csv').read_text().splitlines()))['front_ticks'])
    offers=[(t+3000*i+2)//3 for i in range(len(pages))]
    front=''.join(f'{tag&15} {loc} {t+3000*i}\n' for i,(loc,_,tag,_) in enumerate(words))
    direct=''.join(f'{page} 0 64 {at}\n' for page,at in zip(pages,offers,strict=True))
    a=call([exe[1],'--sg3-read-only',str(tr),str(strict)],front)
    b=call([exe[2],'--profile','sk-hynix-3tb','--timed','1','--anns-dlu','1','--preloaded','1',
            '--tr-ps',str(tr*1000000),'--serial-bank',str(strict)],direct)
    assert a==b
    events=[json.loads(r) for r in a.splitlines()]
    cfg,summary=events[0],events[-1]
    assert cfg['capacity_bytes']==512*2**30 and cfg['arbitration_banks']==(256 if strict else 2048)
    assert cfg['port_ids']==128 and cfg['cores']==2 and cfg['cache_bytes']==2*2048*4096
    assert summary['commands']==summary['requests']==len(pages)
    assert summary['beats']==64*len(pages) and summary['useful_bytes']==4096*len(pages)
    assert summary['cache_hits']>=2 and summary['drained'] and summary['peak_port']==128
    attempts, ticket, refs, beat, sector={},{},{},{},{}
    for i,p in enumerate(pages,1):
        wire=(p&~2047)|((p>>4)&3)<<9|((p>>8)&7)<<6|((p>>6)&3)<<4|(p&15)
        refs[i]=dict(page=p,offer=offers[i-1],media=0,sense=0,finish=0)
        beat[i]=[]; sector[i]=[]
        assert wire<1<<27
    def exp(i):
        p=pages[i-1]
        return (p&~2047)|((p>>4)&3)<<9|((p>>8)&7)<<6|((p>>6)&3)<<4|(p&15)
    def one(e):
        kind=e['kind']
        if kind=='handoff':
            attempts[e['attempt']]=e['id']
        if kind=='sense-issue':
            ticket[e['ticket']]=attempts[e['attempt']]
        if kind=='core':
            i=ticket[e['ticket']]
            assert e['bus']==((pages[i-1]>>4)&1) and e['end_ps']-e['start_ps']==32000
            assert e['bytes']==4096
            return
        i=e['id'] if 'id' in e else attempts[e['attempt']]
        if kind=='submit':
            assert (e['page'],e['logical_page'],e['not_before_ps'])==(exp(i),pages[i-1],offers[i-1])
        if kind=='handoff':
            assert e['addr']==4096*exp(i) and e['bytes']==4096
            refs[i]['axi']=e['axi']
        names={'handoff':'handoff','accepted':'accepted','sense-issue':'sense','sense-media-finish':'media',
            'sense-finish':'finish','decode-ready':'decode','egress-ready':'egress','response-issue':'response','complete':'done'}
        if kind in names:
            refs[i][names[kind]]=e['at_ps']
        if kind=='sector':
            sector[i].append((e['addr'],e['token']))
        if kind=='beat':
            beat[i].append((e['index'],e['token'],e['at_ps']))
    for e in events[1:-1]:
        one(e)
    for i,ref in refs.items():
        r=traces[i]
        assert all(ref[k]==r[k] for k in ref),(name,i,ref,r)
        assert len(ref)==12
        assert sector[i]==[(exp(i)*4096+j*64,exp(i)*64+j+1) for j in range(64)]
        assert [v[:2] for v in beat[i]]==[(j,exp(i)*64+j+1) for j in range(64)]
        assert beat[i][-1][-1]==r['done']
    st=json.loads((run/'stats.json').read_text())
    for name0 in ('commands','senses','cache_hits','core_busy_ps','core_wait_ps','link_busy_ps','peak_accepted','peak_port'):
        assert summary[name0]==st['delivered' if name0=='commands' else name0],name0
    ack=list(struct.iter_unpack('<I',(run/'ack.u32').read_bytes()))
    assert sorted(i for i, in ack)==list(range(len(words)))
    ends=[traces[i+1]['done'] for i, in ack]
    assert ends==sorted(ends)
    tail=0
    for r in ends:
        tail=max(tail,r*3)+4096
    assert st['wall_ticks']==tail
    return dict(case=name,pages=len(pages),compared_fields=12*len(words),sectors=64*len(words),
        core_transfers=st['senses'],cache_hits=st['cache_hits'],bytes=4096*len(words),terminal_ack_ticks=tail,
        reference_sha256=hashlib.sha256(a.encode()).hexdigest())


def main(folder,build):
    if not __debug__ or folder.name!=str(folder):
        raise ValueError('a new local directory name is required')
    out=HERE/folder
    out.mkdir()
    exe=[build/k for k in ('anns_sg3_replay','rolling_page_server','hbf_detailed_read')]
    cases=[]
    data=(DATA/'fees.csv').read_bytes()
    (out/'fees.csv').write_bytes(data)
    # Same bank cross-plane, two cache hits, maximum valid DLU, striped
    # same-bus contention and 145 reads on a single 128-ID port.
    pages=[0,256,2048,0,256,(1<<27)-1,65535,65536,65537,31,32,33]+[3+16*i for i in range(145)]
    words=[(p//16*64,G-i-1,64|(p&15),1) for i,p in enumerate(pages)]
    def save(d,cmd):
        (d/'commands0.bin').write_bytes(b''.join(struct.pack('<4I',*row) for row in cmd))
    save(out,words)
    for strict in (0,1):
        for tr in (2,3,4):
            cases.append(check(out,exe,words,strict,tr))
    neg={}
    for name,col,val in [('dup',1,G-1),('epoch',3,2),('unaligned',0,1),('width',2,80),('capacity',0,1<<29),('dest',1,G)]:
        d=out/name; d.mkdir()
        (d/'fees.csv').write_bytes(data)
        pair=[list(x) for x in words[:2]]
        pair[1][col]=val
        save(d,pair)
        neg[name]=call([exe[0],'--gpu-sq',d,'0','2','0',d/'result','2'],reject=True)
        assert not (d/'result/stats.json').exists()
    for j,data in enumerate(['16 0 0\n','0 1 0\n','0 536870912 0\n','0 0 31\n0 64 1\n','0 0 1 0\n']):
        neg[f'ftl-{j}']=call([exe[1],'--sg3-read-only','2','0'],data,True)
    result=dict(binaries={p.name:digest(p) for p in exe},cases=cases,rejected=neg)
    (out/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--build',type=Path,default=ROOT/'build-e039')
    opt=ap.parse_args()
    main(opt.directory,opt.build.resolve())
