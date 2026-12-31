"""Post-matrix functional stress. One channel, enough requests to wrap IDs and fill the GPU QD."""
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import traceback
from zipfile import ZipFile

E=Path(__file__).resolve().parents[1]
ROOT=E.parents[1]
N=21504
LOCK='/tmp/anns-hbf-e031-cpu.lock'
APP=ROOT/'build-e038-confirm/anns_sg3_replay'
NORMAL=ROOT/'build-e038-confirm/hbf_detailed_read'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check(folder,meta,stage):
    with ZipFile(E/'input/input-001.zip') as z:
        (folder/'fees.csv').write_bytes(z.read('raw/fees.csv'))
    pages=[i*16 for i in range(N)]
    (folder/'pages0.u32').write_bytes(struct.pack(f'<{N}I',*pages))
    subprocess.run([APP,folder,'0','2','0',folder,str(N)],check=True,timeout=120)
    stats=json.loads((folder/'stats.json').read_bytes())
    with (folder/'trace.csv').open() as f:
        rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
    ordered=sorted(rows,key=lambda x:x['id'])
    # Reconstruct offer from the original 1 ns pacing and the serial ACK
    # schedule, without using the candidate's offered times.
    with (folder/'fees.csv').open() as f:
        front=int(next(csv.DictReader(f))['front_ticks'])
    tail=0
    acks=[]
    for t in sorted(r['done'] for r in rows):
        tail=max(tail,t*3)+4096
        acks.append(tail)
    assert stats['peak_qd']==20000 and tail==stats['wall_ticks']
    port=0
    offers=[]
    for i,r in enumerate(ordered):
        now=max(front,port,acks[i-20000] if i>=20000 else 0)
        port=now+3000
        offers.append((now+2)//3)
        assert r['id']==i+1 and r['offer']==offers[-1] and r['page']==pages[i]
        assert r['axi']==i%16384
    assert offers[-1]-offers[0]>(N-1)*1000
    data=''.join(f'{p} 0 64 {t}\n' for p,t in zip(pages,offers,strict=True)).encode()
    argv=[str(NORMAL),'--profile','sk-hynix-3tb','--anns-dlu','1','--preloaded','1','--timed','1']
    # Limit *pre-registration* in the generic host. Keep more than 128
    # ready to avoid starving the ID pool. We compare every handoff and
    # completion and recompute all external offers from the ACK clock.
    if stage:
        argv+=['--qd',str(stage)]
    meta['reference']=argv
    meta['input_sha256']=hashlib.sha256(data).hexdigest()
    proc=subprocess.run(argv,input=data,capture_output=True,timeout=180)
    (folder/'normal.stderr').write_bytes(proc.stderr)
    meta['normal_sha256']=hashlib.sha256(proc.stdout).hexdigest()
    # Archive interesting raw events. Generic Host checks all 64 beats on
    # every completion and fails if a sector is missing, duplicated or wrong.
    with gzip.open(folder/'normal.jsonl.gz','xb',compresslevel=1) as f:
        for line in proc.stdout.splitlines(keepends=True):
            if not line.startswith((b'{"kind":"sector"',b'{"kind":"beat"')):
                f.write(line)
    proc.check_returncode()
    fields={'handoff':'handoff','accepted':'accepted','sense-issue':'sense','sense-media-finish':'media',
            'sense-finish':'finish','decode-ready':'decode','egress-ready':'egress',
            'response-issue':'response','complete':'done'}
    seen={k:set() for k in fields}
    ids={}
    with gzip.open(folder/'normal.jsonl.gz','rb') as f:
        for line in f:
            r=json.loads(line)
            k=r['kind']
            if k=='summary':
                for key in ('peak_accepted','peak_port','senses','core_wait_ps','core_busy_ps','cache_hits','link_busy_ps'):
                    assert r[key]==stats[key],key
                assert r['beats']==N*64 and r['drained']
                meta['normal_summary']=r
            if k not in fields:
                continue
            if k=='handoff':
                ids[r['attempt']]=r['id']
                assert ordered[r['id']-1]['axi']==r['axi']
            i=r['id'] if k=='complete' else ids[r['attempt']]
            assert i not in seen[k]
            seen[k].add(i)
            assert ordered[i-1][fields[k]]==r['at_ps'],(k,i,r,ordered[i-1])
    assert all(len(v)==N for v in seen.values()) and 'normal_summary' in meta
    meta.update(verified_timestamps=(len(fields)+1)*N,verified_axi=N,peak_qd=stats['peak_qd'],
                credits_reused=N-20000,ids_after_wrap=N-16384)


def main():
    name=sys.argv[1]
    stage=0 if len(sys.argv)==2 else int(sys.argv[2])
    assert stage in (0,256)
    if not re.fullmatch('deep-[a-z0-9-]+',name) or not __debug__:
        raise SystemExit('need new deep-* label and assertions')
    folder=E/'analysis'/name
    folder.mkdir()
    now=lambda:datetime.now(timezone.utc).isoformat()
    meta=dict(status='running',started=now(),project_cpu_lock=LOCK,mode='functional',threads=1,gpu_ids=[],
              pages=N,command=sys.argv,app_sha256=sha(APP),reference_sha256=sha(NORMAL),script_sha256=sha(Path(__file__)))
    try:
        with open(LOCK,'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            meta['acquired']=now()
            check(folder,meta,stage)
        meta['status']='pass'
    except BaseException:
        meta.update(status='failed',failure=traceback.format_exc())
        raise
    finally:
        meta.update(finished=now(),files={p.name:sha(p) for p in sorted(folder.iterdir())})
        (folder/'check.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
