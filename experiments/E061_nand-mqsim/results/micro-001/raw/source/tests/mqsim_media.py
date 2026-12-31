"""Compare SG3 to an isolated native MQSim engine. Optional fresh output directory."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

SG3, NATIVE, MUTABLE = (Path(p).resolve() for p in sys.argv[1:4])
EMPTY = 2**64-1

def run(*args, stdin=None, reject=False):
    p = subprocess.run(list(map(str,args)), text=True, input=stdin, capture_output=True, timeout=30)
    assert (p.returncode == 1 and p.stderr) if reject else (p.returncode == 0), (args,p.stderr)
    return p.stdout

def rows(path):
    with path.open() as f:
        data = [{k:(v if k=='kind' else int(v)) for k,v in r.items()} for r in csv.DictReader(f)]
    assert sorted(x['id'] for x in data)==list(range(1,len(data)+1))
    return sorted(data,key=lambda x:x['id'])

def fixture(path, pages):
    with (path/'fees.csv').open('x') as f:
        print('rep,batch,group,pages,front_ticks,pre_ticks,free_ticks,busy_ticks,post_ticks',file=f)
        for i in range(32):
            n = 524288 if i%2==0 else (11559448-16*524288)//16+(i//2<8)
            print(f'0,{i//2},{i%2},{n},1,1,1,1,1',file=f)
    (path/'commands0.bin').write_bytes(b''.join(
        struct.pack('<4I',p//16*64,i,64+p%16,1) for i,p in enumerate(pages)))

def read_case(root, name, tr, pages, mode='multiplane', n=8, spacing=1000, bundles=None):
    path = root/f'{name}-{tr}'
    path.mkdir()
    fixture(path,pages)
    run(SG3,'--nand',mode,'--limits',n,spacing,4096,1000,'--gpu-sq',path,0,tr,int(n==1),path,len(pages))
    stamps, media = rows(path/'trace.csv'), rows(path/'nand.csv')
    assert len(stamps)==len(media)==len(pages)
    bundles = bundles or list(range(1,len(pages)+1))
    # Derive all physical tuples and arrival times from the fixture. 1 ps
    # first issue, 63 ps request serialization, 23 ns ingress propagation.
    lines = []
    for i,(p,t,m,b) in enumerate(zip(pages,stamps,media,bundles,strict=True)):
        x = p//16
        addr = (x%4,x//4%32,x//32768,x//128%256)
        at = 23064+i*spacing
        assert p%16==m['channel']==0 and p==t['page'] and t['accepted']==at
        assert addr==tuple(m[k] for k in ('die','lane','block','media_row'))
        lines.append(' '.join(map(str,(i+1,at,*addr,b,'R')))+'\n')
    trace = ''.join(lines)
    (path/'fixture.txt').write_text(trace)
    (path/'native.csv').write_text(run(NATIVE,tr,stdin=trace))
    ref = rows(path/'native.csv')
    assert len(ref)==len(pages)
    for t,m,r in zip(stamps,media,ref):
        assert r['ready']-r['start']==tr*10**6 and r['lpa']==EMPTY
        assert m['core_start']>=max(t['accepted'],m['valid'])
        assert m['core_end']==m['core_start']+32000==t['finish']-2000
        assert t['finish']+100000==t['decode']<=t['egress']==m['unpin']<=t['response']<t['done']
        if m['kind']=='miss':
            assert t['media']==m['valid'] and m['arb_release']==(t['finish'] if n==1 else t['media'])
        else:
            assert t['media']==t['sense']==m['arb_release']==0
    assert stamps[0]['sense']==ref[0]['start'] and stamps[0]['media']==ref[0]['ready']
    if name=='hot':
        assert [m['kind'] for m in media]==['miss']+['join']*(tr-1)+['hit']
        assert len({m['command'] for m in media})==1 and len({r['start'] for r in ref})==tr+1
    elif name=='independent':
        assert ref[1]['start']-stamps[1]['sense']==tr*10**6-spacing
    elif name=='strict':
        assert stamps[1]['sense']-ref[1]['start']==34000
    else:
        for i,(t,m,r) in enumerate(zip(stamps,media,ref)):
            assert (t['sense'],t['media'],m['width'])==(r['start'],r['ready'],r['width'])
            assert [j for j,k in enumerate(media) if k['command']==m['command']]==[
                j for j,b in enumerate(bundles) if b==bundles[i]]
        if name=='shared_core':
            assert media[1]['core_start']==media[0]['core_end']>ref[1]['ready']
        if name=='separate_core':
            assert media[1]['core_start']==ref[1]['ready']
    return dict(case=name,tr_us=tr,requests=len(pages),native_commands=len(set(bundles)),
                sg3_commands=len({m['command'] for m in media}),
                expected_difference=name in ('hot','independent','strict'))

def mixed_case(root,tr):
    path = root/f'mixed-{tr}'
    path.mkdir()
    # Two dies. A read waits behind a program, then erase clears the page.
    trace = ''.join(f'{i} {23064+1000*i} {int(i==2)} 0 0 0 {i} {op}\n'
                    for i,op in enumerate('PRRERPR',1))
    (path/'fixture.txt').write_text(trace)
    for label,exe in [('native',NATIVE),('eventlab',MUTABLE)]:
        (path/f'{label}.csv').write_text(run(exe,tr,stdin=trace))
    r = rows(path/'native.csv')
    assert r==rows(path/'eventlab.csv')
    assert [row['lpa'] for row in r]==[1,EMPTY,1,EMPTY,EMPTY,6,6]
    assert r[1]['ready']<r[0]['ready']==r[2]['start']
    assert [x['ready']-x['start'] for x in r]==[100000000,tr*10**6,tr*10**6,1000000000,
                                                 tr*10**6,100000000,tr*10**6]
    return dict(case='mixed',tr_us=tr,requests=len(r),native_commands=len(r),
                eventlab_commands=len(r),expected_difference=False)

def check(root):
    root.mkdir()
    report = []
    for tr in (2,3,4):
        def test(name,pages,*args,**kwargs):
            report.append(read_case(root,name,tr,pages,*args,**kwargs))
        test('cold',[0],'independent')
        test('same_plane',[0,2048,4096],'independent')
        test('shared_core',[0,32],'independent')
        test('separate_core',[0,16],'independent')
        test('different_row',[0,2048,4352])
        test('same_row',[0,2048,2304,4096,526336,526848],bundles=[1,2,2,4,5,2])
        test('no_lookahead',[0,256])
        test('independent',[0,256],'independent')
        test('strict',[0,256],'independent',1)
        test('hot',[0]*(tr+1),'independent',spacing=1000000)
        report.append(mixed_case(root,tr))
    for bad in ['1 0 0 0 0 0 1 R\n2 1000 0 1 0 0 1 R\n',
                '1 0 0 0 0 0 1 R\n2 1000 0 1 0 1 1 R\n','1 0 0 32 0 0 1 R\n']:
        run(NATIVE,2,stdin=bad,reject=True)
    (root/'cases.json').write_text(json.dumps(report,indent=2)+'\n')
    print(len(report),'MQSim media cases passed, including explicit differences')

if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions required')
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[4]) if len(sys.argv)==5 else Path(tmp)/'raw')
