"""Explore the four requests in Zhang et al., section III-C. This is a public diagnostic."""
from pathlib import Path
import fcntl
import gzip
import hashlib
import json
import subprocess
import sys
from events import inspect
from probe import PROFILE, BASE, ROOT, digest

ARGS=dict(PROFILE,channels=1,link_rate=192)
TRACE=[(page,0,64) for page in (0,32,4,128)]
DATA=''.join(f'{p} {a} {n}\n' for p,a,n in TRACE).encode()
EXE=BASE.parent/'results/cube-001/raw/hbf_detailed_read'
EXPECTED='0ad9cc87f50207a5a970bd024c006cba031f90d747551cae3b28a05ba39c04a4'
def cli():
    return [str(EXE.relative_to(ROOT)),*[s for k,v in ARGS.items() for s in ('--'+k.replace('_','-'),str(v))]]

def run(dest):
    dest.mkdir()
    (dest/'input.tsv').write_bytes(DATA)
    with open('/tmp/anns-hbf-e031-cpu.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        assert digest(EXE)==EXPECTED
        p=subprocess.run(cli(),input=DATA,cwd=ROOT,capture_output=True,timeout=30)
    with gzip.open(dest/'raw.jsonl.gz','xb') as f:
        f.write(p.stdout)
    meta=dict(command=cli(),binary=EXPECTED,stderr=p.stderr.decode(),code=p.returncode,
              sha256=hashlib.sha256(p.stdout).hexdigest(),input_sha256=digest(dest/'input.tsv'))
    (dest/'receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
    assert p.returncode==0

def check(dest):
    r=json.loads((dest/'receipt.json').read_text())
    assert r['command']==cli() and r['binary']==digest(EXE)==EXPECTED and r['code']==0
    assert (dest/'input.tsv').read_bytes()==DATA and digest(dest/'input.tsv')==r['input_sha256']
    out=gzip.decompress((dest/'raw.jsonl.gz').read_bytes())
    assert hashlib.sha256(out).hexdigest()==r['sha256']
    events=[json.loads(x) for x in out.splitlines()]
    counters=inspect(events,TRACE,ARGS)
    assert counters['senses']==4 and counters['high']['sensing']==3
    time=[{} for _ in TRACE]
    requests={}
    tickets={}
    for e in events:
        key=e['kind']
        if key=='handoff':
            requests[e['attempt']]=e['id']-1
        if key=='sense-issue':
            tickets[e['ticket']]=requests[e['attempt']]
        if key=='core':
            timing=time[tickets[e['ticket']]]
            timing['core_bus']=e['bus']
            timing['core_start_ps']=e['start_ps']
            timing['core_end_ps']=e['end_ps']
            timing['core_wait_ps']=e['start_ps']-e['at_ps']
        elif key in ('handoff','accepted','sense-issue','sense-finish','decode-ready','response-issue','delivered'):
            time[requests[e['attempt']]][key+'_ps']=e['at_ps']
    one,other,plane,conflict=time
    assert other['core_bus']!=one['core_bus']==plane['core_bus']==conflict['core_bus']
    assert one['core_wait_ps']==other['core_wait_ps']==conflict['core_wait_ps']==0
    assert plane['core_wait_ps']>0 and plane['core_start_ps']==one['core_end_ps']
    assert conflict['sense-issue_ps']==one['sense-finish_ps']
    assert other['response-issue_ps']>other['decode-ready_ps']
    return dict(counters=counters,per_request_ps=time)

if __name__=='__main__':
    dest=BASE/sys.argv[1]
    if sys.argv[2:]==['run']:
        run(dest)
    print(json.dumps(check(dest),indent=2))
