"""Translate q0's original corpus allocation into the 480 GiB region of a Table 3 device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import util
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

ROOT=Path(__file__).resolve().parents[2]
spec=util.spec_from_file_location('stack_replay',ROOT/'calibration/laion-stack-channels/replay.py')
stack=util.module_from_spec(spec)
spec.loader.exec_module(stack)
PIN='d10a1bb13ac34b099137f8870eed4b1bfb451f03ec7377791235a165f80059e7'
PAGE=4096
ORIGIN=480*(1<<30)//PAGE


def run(args,arm):
    out=args.work/arm
    rounds,pages,answer=stack.archive.prepare_input(args.closure,out,arm)
    fixture=json.loads((args.closure/arm/'result.json').read_text())
    query_pair=stack.npy_prefix(args.vectors/'query.npy','<f4',512,4096)
    assert hashlib.sha256(query_pair).hexdigest()==fixture['queries_sha256']
    query=struct.unpack('<512f',query_pair[:2048])
    assert list(struct.unpack('<10q',stack.npy_prefix(args.vectors/'truth.npy','<i8',10,80)))==answer
    raw=(out/'q0.payload.bin').read_bytes()
    originals={p:raw[j*PAGE:(j+1)*PAGE] for j,p in enumerate(pages)}
    canaries=sorted({group[0] for group in rounds} | {group[-1] for group in rounds})
    expected={p:bytes(b^255 for b in originals[p]) for p in canaries}
    expected.update({ORIGIN+p:data for p,data in originals.items()})
    assert all(((ORIGIN+p)*PAGE)&0xffffffff == (p*PAGE)&0xffffffff for p in canaries)
    (out/'both.pages').write_text(''.join(f'{p}\n' for p in sorted(expected)))
    (out/'both.payload.bin').write_bytes(b''.join(expected[p] for p in sorted(expected)))
    commands=['CAPACITY']+[f'MAP {p}' for p in sorted(expected)]+['BEGIN']
    for line in (out/'local.protocol').read_text().splitlines():
        tag,*v=line.split()
        if tag=='WAIT':
            commands.append(line)
        if tag=='READ':
            high=[ORIGIN+int(s)//PAGE for s in v[2::2]]
            commands.append(f'READ bank {len(high)} '+' '.join(f'{p*PAGE} {PAGE}' for p in high))
    commands+=['DRAIN','RD-PHYS','FTL','BEGIN',
               f'READ bank {len(canaries)} '+' '.join(f'{p*PAGE} {PAGE}' for p in canaries),'DRAIN','QUIT']
    protocol=out/'high.protocol'
    protocol.write_text('\n'.join(commands)+'\n')
    cli=[args.server,out/'both.pages','--ftl','0','1','1','2720000','75000000','2000000000',
         '--pool','16','--ocp-512gib','--frames','16']
    env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    with protocol.open() as src,(out/'response').open('w') as dst,(out/'stderr').open('w') as err:
        subprocess.run(cli,stdin=src,stdout=dst,stderr=err,env={**env,'HBF_FTL_TRACE':str(out/'events'),
                                                                'HBF_PAYLOAD_IMAGE':str(out/'both.payload.bin')},timeout=900,check=True)
    maps={}
    returned={}
    seen=set()
    hashes=[]
    scores=[]
    begin=0
    for line in (out/'response').open():
        tag,*v=line.split()
        if tag=='CAPACITY':
            capacity=list(map(int,v))
            assert capacity[:6]==[512<<30,(512<<30)-(256<<20),256<<20,0,0,512<<30]
        elif tag=='MAP':
            page,gen,*coords=map(int,v)
            assert not gen and tuple(coords)==stack.physical(page,16)
            maps[page]=tuple(coords)
        elif tag=='BEGIN':
            begin+=1
        elif tag=='PAGE':
            address,size,tick=map(int,v[:3]);p,off=divmod(address,PAGE)
            data=bytes.fromhex(v[3])
            assert not off and size==PAGE and data==expected[p] and p not in seen
            returned[p]=data
            seen.add(p)
            if begin==1:
                for j,vec in enumerate(struct.iter_unpack('<512f',data)):
                    scores.append((sum((a-b)*(a-b) for a,b in zip(query,vec)),2*(p-ORIGIN)+j))
        elif tag=='READ':
            if begin==1:
                group=rounds[len(hashes)]
                assert returned.keys()=={ORIGIN+p for p in group}
                h=hashlib.sha256()
                for p in group:
                    h.update(struct.pack('<Q',p));h.update(returned[ORIGIN+p])
                hashes.append(h.hexdigest())
            else:
                assert returned.keys()==set(canaries)
            returned.clear()
        elif tag=='RD-PHYS':
            assert list(map(int,v[:3]))==[len(pages),0,len(pages)]
        elif tag=='FTL':
            assert list(map(int,v))==[0]*6
    assert maps.keys()==seen==expected.keys() and len(hashes)==len(rounds)
    assert [p for _,p in sorted(scores)[:10]]==answer
    actual_senses=set()
    with (out/'events').open() as inp:
        for line in inp:
            v=line.split()
            if v[:2]==['NAND','sense-issue']:
                coords=tuple(map(int,v[4:]))
                assert coords not in actual_senses
                actual_senses.add(coords)
    assert actual_senses==set(maps.values())
    return dict(rounds=len(rounds),q0_original_top10=answer,q0_pages=len(pages),after_query_low_canaries=len(canaries),
                physical_senses=len(actual_senses),allocation_base_bytes=ORIGIN*PAGE,
                first_page_byte_address=(ORIGIN+min(pages))*PAGE,last_page_byte_address=(ORIGIN+max(pages))*PAGE,
                original_q0_sha256=stack.archive.sha(out/'q0.payload.bin'),per_round_original_id_payload_sha256=hashes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/rolling_page_server-ocp-capacity-d10a1bb1')
    p.add_argument('--closure',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-cuda-physical-verified')
    p.add_argument('--vectors',type=Path,default=ROOT/'build/laion-ivf/graph-v1')
    p.add_argument('--work',type=Path,default=ROOT/'build/hbf-ftl-audit/laion-ocp-high')
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('laion-high.json'))
    args=p.parse_args()
    assert stack.archive.sha(args.server)==PIN
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={arm:pool.submit(run,args,arm) for arm in ('ivf','graph-exact')}
        results={arm:j.result() for arm,j in jobs.items()}
    assert stack.archive.sha(args.server)==PIN
    args.out.write_text(json.dumps(dict(server_sha256=PIN,arms=results),indent=2)+'\n')


if __name__=='__main__':
    main()
