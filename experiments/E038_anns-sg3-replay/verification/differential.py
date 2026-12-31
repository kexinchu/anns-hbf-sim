"""Independent 1 ns page-pacing parity, checking every exported timestamp and ACK."""
import argparse
import csv
import fcntl
import gzip
import json
import struct
import subprocess
from hashlib import sha256
from pathlib import Path

from fixtures import HERE, fixtures, digest
from reference import LOCK, ROOT, CASES, EXE, command, check

APP=ROOT/'build-e038/anns_sg3_replay'
FEES=HERE.parent/'results/input-001/raw/fees.csv'


def run(dirpath, capture):
    if capture:
        dirpath.mkdir(exist_ok=False)
    records=[]
    for name,tr,serial in CASES:
        key=f'{name}-{tr}-{serial}'
        test=dirpath/key
        ref=HERE/'reference-001'/f'{key}.jsonl.gz'
        sequence=fixtures()[name]
        # The ANNS endpoint supports fixed 1ns pacing only.
        actual=[(p, i*1000) for i,(p,t) in enumerate(sequence)]
        repeated=sequence!=actual
        if repeated:
            ref=test/'paced.jsonl.gz'
        if capture:
            test.mkdir(exist_ok=False)
            (test/'fees.csv').write_bytes(FEES.read_bytes())
            (test/'pages0.u32').write_bytes(b''.join(struct.pack('<I',p) for p,_ in actual))
            with open(LOCK) as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if repeated:
                    data=''.join(f'{p} 0 64 {t}\n' for p,t in actual).encode()
                    raw=subprocess.check_output([EXE,*command(tr,serial)],input=data,timeout=20)
                    with open(ref,'xb') as f:
                        f.write(gzip.compress(raw,mtime=0))
                subprocess.run([APP,test,'0',str(tr),str(serial),test,str(len(actual))],check=True,timeout=20)
        assert (test/'fees.csv').read_bytes()==FEES.read_bytes()
        assert (test/'pages0.u32').read_bytes()==b''.join(struct.pack('<I',p) for p,_ in actual)
        raw=gzip.decompress(ref.read_bytes())
        expected,summary=check(actual,tr,serial,raw)
        with open(test/'trace.csv') as f:
            rows=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
        with open(test/'groups.csv') as f:
            group,=({k:int(v) for k,v in r.items()} for r in csv.DictReader(f))
        with FEES.open() as f:
            front=int(next(csv.DictReader(f))['front_ticks'])
        origin=(front+2)//3
        assert group['publish']==group['first']==front
        assert group['last']==front+3000*(len(actual)-1)
        assert sorted(expected)==sorted(x['id'] for x in rows)
        ack=0
        diffs=[]
        for row in rows:
            i=row['id']
            want=expected[i]
            assert sorted(want)==sorted(row)
            ack=max(ack,row['done']*3)+4096
            corrected={k:(v if k in ('axi','id','page') or (v==0 and k in ('sense','media','finish'))
                            else v-origin) for k,v in row.items()}
            for k,v in corrected.items():
                if v!=want[k]:
                    diffs.append(dict(id=i,field=k,reference=want[k],actual=v))
        stats=json.loads((test/'stats.json').read_text())
        assert group['ready']==group['end']==ack==stats['wall_ticks']
        assert stats['drained'] and stats['rx_ticks']==4096*len(rows)
        for k in ('core_busy_ps','core_wait_ps','senses','cache_hits','peak_port','peak_accepted','link_busy_ps','max_link_ps'):
            if stats[k]!=summary[k]:
                diffs.append(dict(id='stats',field=k,reference=summary[k],actual=stats[k]))
        records.append(dict(test=key,changed_to_1ns=repeated,pages=len(actual),fields_per_page=13,
                            paced_sha=digest(actual),original_reference_sha=sha256(raw).hexdigest(),
                            app_trace_sha=sha256((test/'trace.csv').read_bytes()).hexdigest(),
                            differences=len(diffs),sample=diffs[:4]))
    print(json.dumps(dict(app_sha=sha256(APP.read_bytes()).hexdigest(),
                          detailed_sha=sha256(EXE.read_bytes()).hexdigest(),
                          app_source=sha256((ROOT/'src/anns_sg3_replay.cpp').read_bytes()).hexdigest(),
                          checks=records),indent=2))
    assert sum(c['differences'] for c in records)==0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--capture',action='store_true')
    args=parser.parse_args()
    assert __debug__
    run(args.dest,args.capture)
