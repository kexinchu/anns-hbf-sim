"""Test the full exported aperture with sparse real payloads, aliases and physical relocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE = 4096
GIB = 1 << 30
MIB = 1 << 20
STRIDE = 256
EXPORTED = 512 * GIB
CAPACITY_FIELDS = ('exported_bytes','application_bytes','host_reserve_bytes','alignment_bytes',
                   'hidden_bytes','raw_bytes','page_bytes','block_bytes','channels','dies_per_channel','banks_per_die','grade')


def physical(page, block_pages):
    block, left = divmod(page,STRIDE*block_pages)
    row,left = divmod(left,STRIDE)
    bank,ch = divmod(left,16)
    return ch,0,bank,block,row


def global_page(coords, block_pages):
    channel,die,bank,block,row = coords
    assert not die
    return ((block*block_pages+row)*16+bank)*16+channel


def case(server,root,mib):
    slot_bytes = mib*MIB
    block_pages = slot_bytes//PAGE
    app = EXPORTED - STRIDE*slot_bytes
    last = app//PAGE-1
    first = last - (block_pages-1)*STRIDE
    fault_page = first+STRIDE
    aliases = [7,4*GIB//PAGE+7,32*GIB//PAGE+7,256*GIB//PAGE+7]
    pages = sorted(set(aliases+[0,4*GIB//PAGE-1,4*GIB//PAGE,32*GIB//PAGE-1,32*GIB//PAGE,first,fault_page,last]))
    image,data,trace = [root/f'{mib}.{ext}' for ext in ('pages','data','trace')]
    payload = {p:hashlib.shake_256(structured(mib,p)).digest(PAGE) for p in pages}
    image.write_text(''.join(f'{p}\n' for p in pages))
    data.write_bytes(b''.join(payload[p] for p in pages))
    grade = 2 if mib==2 else 3
    cmd = [server,image,'--ftl','0','1','1','2720000','75000000','2000000000']
    if mib==2:
        cmd+=['2']
    # Fault and CECC intentionally precede the aperture that makes their pages legal.
    kind = 'unusable' if mib==2 else 'reusable'
    cmd += ['--program-fault',str(fault_page),kind,'1','--cecc-at',str(last),'1','--pool','1',
            '--device-spares-per-bank','1','--ocp-512gib','--block-mib',str(mib)]
    snapshot=[f'MAP {p}' for p in pages]+[f'MEDIA-MAP {p}' for p in (first,fault_page,last)]
    def read(selected):
        return f'READ bank {len(selected)} '+' '.join(f'{p*PAGE} {PAGE}' for p in selected)
    protocol=['CAPACITY','POOL',*snapshot,'BEGIN',read(pages),'DRAIN','FTL','CECC','RECOVERY','POOL',
              *snapshot,read(pages),f'READ bank 1 {app-64} 64','DRAIN','QUIT']
    env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    # The 4 MiB case programs a 1024-page prefix during recovery. Debug builds
    # can take over 90 wall-clock seconds even when every simulated tick is identical.
    proc=subprocess.run(cmd,input='\n'.join(protocol)+'\n',text=True,capture_output=True,timeout=300,
                        env={**env,'HBF_PAYLOAD_IMAGE':str(data),'HBF_FTL_TRACE':str(trace)})
    assert proc.returncode==0,proc.stderr
    rows=[x.split() for x in proc.stdout.splitlines()]
    cap=dict(zip(CAPACITY_FIELDS,map(int,next(x for x in rows if x[0]=='CAPACITY')[1:]),strict=True))
    assert list(cap.values())==[EXPORTED,app,16*slot_bytes,240*slot_bytes,STRIDE*slot_bytes,
                                EXPORTED+STRIDE*slot_bytes,PAGE,slot_bytes,16,1,16,grade]
    for tag in ('MAP','MEDIA-MAP'):
        mappings=[list(map(int,x[1:])) for x in rows if x[0]==tag]
        n=len(mappings)//2
        for a,b in zip(mappings[:n],mappings[n:],strict=True):
            p=a[0]
            assert a[:2]==[p,0] and tuple(a[2:])==physical(p,block_pages)
            assert b[:2]==[p,int(p in (first,fault_page,last))]
            if b[1]:
                hidden=int(tag=='MEDIA-MAP' and kind=='unusable')
                assert tuple(b[2:])==physical(p+block_pages*STRIDE*(1+hidden),block_pages)
            else:
                assert b==a
    by_phase=[]
    verified=[]
    for tag,*values in rows:
        if tag=='PAGE':
            addr,size,tick=map(int,values[:3])
            p,off=divmod(addr,PAGE)
            assert bytes.fromhex(values[3])==payload[p][off:off+size] and 0<=off<=PAGE-size
            verified.append((addr,size))
        if tag=='READ':
            by_phase.append(sorted(verified))
            verified=[]
    expect=sorted((p*PAGE,PAGE) for p in pages)
    assert by_phase==[expect,expect,[(app-64,64)]]
    stats=lambda tag:[list(map(int,x[1:])) for x in rows if x[0]==tag]
    assert stats('CECC')==[[1,1,1]]
    assert stats('RECOVERY')==[[1,1,1,2,block_pages+2,block_pages]]
    assert stats('FTL')[0][:3]==[1,block_pages,block_pages]
    assert all(p[1:4]==[16,0,16] for p in stats('POOL'))
    events=[x.split() for x in trace.read_text().splitlines()]
    fails=[x for x in events if x[0]=='PROGRAM-FAIL']
    assert len(fails)==1 and int(fails[0][1])==fault_page
    commits=[x for x in events if x[0]=='COMMIT']
    assert len(commits)==1 and int(commits[0][1])==first
    after=int(commits[0][-1])
    senses={tuple(map(int,e[4:])) for e in events if e[:2]==['NAND','sense-issue'] and int(e[2])>after}
    maps=stats('MEDIA-MAP')
    assert all(tuple(r[2:]) in senses for r in maps if r[1])
    last_host=stats('MAP')[-1][2:]
    last_media=maps[-1][2:]
    assert global_page(last_host,block_pages)*PAGE+PAGE-1==EXPORTED-1
    return dict(capacity=cap,aliases_byte_addresses=[p*PAGE for p in aliases],initial_last_page=last,
                last_application_byte=app-1,exported_last_byte_mapped_via_host_pool=EXPORTED-1,
                last_host_coords=last_host,last_physical_coords=last_media,
                fault_kind=kind,recovery=stats('RECOVERY')[0],ftl=stats('FTL')[0],cecc=stats('CECC')[0],
                last_verified_return_sha256=hashlib.sha256(payload[last][-64:]).hexdigest(),
                independently_verified_read_bytes=sum(size for phase in by_phase for _,size in phase),
                input_sha256=hashlib.sha256(data.read_bytes()).hexdigest())


def structured(mib,page):
    return f'capacity/{mib}MiB/{page}'.encode()


def validate_configs(server,root):
    path=root/'control.pages'
    path.write_text('0\n')
    base=[server,path,'--ftl','0','1','1','2720000','75000000','2000000000']
    def invoke(options,protocol):
        return subprocess.run(base+options,input=protocol,text=True,capture_output=True,timeout=20)
    legacy=invoke([],'CAPACITY\nQUIT\n')
    assert legacy.returncode==0 and [int(x) for x in legacy.stdout.splitlines()[1].split()[1:]]==[
        4*GIB,2*GIB,2*GIB,0,0,4*GIB,PAGE,MIB,2,1,16,1]
    malformed=[['--ocp-512gib'],['1','--ocp-512gib','--pool','1'],
               ['--ocp-512gib','--pool','1','--host-channels','4'],['--block-mib','3']]
    for opts in malformed:
        assert invoke(opts,'QUIT\n').returncode!=0
    for opts,max_page in [( [],2*GIB//PAGE ),(['--ocp-512gib','--pool','1'],(EXPORTED-STRIDE*MIB)//PAGE)]:
        path.write_text(str(max_page)+'\n')
        assert invoke(opts,'QUIT\n').returncode!=0
    path.write_text('0\n')
    even=invoke(['--ocp-512gib','--pool','16'],'CAPACITY\nQUIT\n')
    assert even.returncode==0 and int(even.stdout.splitlines()[1].split()[4])==0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    server=args.server.resolve()
    sha=hashlib.sha256(server.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        results={str(m):case(server,root,m) for m in (1,2,4)}
        validate_configs(server,root)
    assert hashlib.sha256(server.read_bytes()).hexdigest()==sha
    if args.out:
        args.out.write_text(json.dumps(dict(server_sha256=sha,block_mib=results),indent=2)+'\n')
    print('PASS 512 GiB exported, 4/32 GiB boundaries, last public byte, three block sizes, hidden replacement and real bytes')


if __name__=='__main__':
    main()
