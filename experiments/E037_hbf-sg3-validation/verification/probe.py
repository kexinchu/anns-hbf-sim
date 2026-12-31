"""T133 E037 release probes. Refuse to replace a previous raw attempt."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from events import inspect, require

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
PROFILE=dict(channels=16, dies=4, banks=32, blocks=256, cores=2, core_bytes_ns=128,
             planes=8, serial_bank=0, port_ids=128, mocs=4096, mocs_supported=4096,
             tr_ps=2_000_000, sk_stages=1, link_rate=188, mode='burst', burst_cap=1, qd=128,
             require_32g=1)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def plan():
    yield 'new-pages', 'cold', {}
    yield 'new-pages-192', 'cold', dict(link_rate=192)
    yield 'serial-groups', 'cold', dict(serial_bank=1)
    yield 'port-limit', 'cold', dict(port_ids=16)
    yield 'tsv-limit', 'cold', dict(core_bytes_ns=32)
    yield 'same-bank-parallel', 'group', {}
    yield 'same-bank-strict', 'group', dict(serial_bank=1)
    yield 'fifo', 'fifo', dict(qd=1)
    yield 'fifo-split', 'fifo', dict(qd=1,mode='split')
    yield 'race-split', 'race', dict(mode='split',qd=16)
    yield 'race-burst', 'race', dict(qd=16)
    yield 'timed', 'race', dict(qd=16,pace_ps=21945)
    yield 'table3', 'last', dict(banks=16,dies=1,planes=1,cores=1,blocks=2048)
    yield 'mapping', 'last', dict(banks=16,planes=1,blocks=512)
    yield 'highest', 'last', {}
    yield 'warm-last', 'last', dict(warm=1)
    yield 'reject-oob', 'oob', {}
    yield 'reject-cross', 'cross', {}
    yield 'reject-capacity', 'race', dict(blocks=512)
    yield 'reject-plane', 'race', dict(planes=12)
    yield 'reject-link', 'race', dict(link_rate=256)
    yield 'reject-port', 'race', dict(port_ids=16385)
    yield 'reject-warm3', 'fifo', dict(warm=1)
    yield 'reject-flags', 'race', dict(serial_bank=2)
    yield 'reject-mixed-arrival', 'race', dict(pace_ps=500,timed=1)
    yield 'reject-feedback', 'race', dict(producer_stride=1,timed=1)

def evaluate(rows,data,profile):
    trace = [tuple(map(int,x.split())) for x in data.decode().splitlines()]
    return inspect(rows,trace,profile)

def run(binary,where):
    directory=BASE/where
    directory.mkdir()
    with (directory/'run.jsonl').open('x') as receipt:
        exe=digest(binary)
        for key,file,updates in plan():
            profile={**PROFILE, **updates}
            cli=[str(binary.relative_to(ROOT))]
            for k,v in profile.items(): cli.extend(['--'+k.replace('_','-'),str(v)])
            data=(BASE/'inputs'/(file+'.tsv')).read_bytes()
            result=dict(key=key,cli=cli,exe_sha256=exe,input=file,input_sha256=hashlib.sha256(data).hexdigest())
            try:
                with open('/tmp/anns-hbf-e031-cpu.lock','a') as f:
                    fcntl.flock(f,fcntl.LOCK_EX)
                    require(digest(binary)==exe,'executable changed')
                    x=subprocess.run(cli,input=data,cwd=ROOT,capture_output=True,timeout=90)
                result.update(exit=x.returncode,stderr=x.stderr.decode(),stdout_sha256=hashlib.sha256(x.stdout).hexdigest())
                with gzip.open(directory/(key+'.jsonl.gz'),'xb',compresslevel=3) as g:g.write(x.stdout)
            except Exception as e:
                result.update(error=str(e))
            print(json.dumps(result),file=receipt,flush=True)

def check(where):
    directory=BASE/where
    assert digest(BASE/'sealed.json')=='6f968c1cc05d8ccccbf4d5789cb16f6e28d7a76acaf6cb7f1ce45656ae52b087'
    seal=json.loads((BASE/'sealed.json').read_text())
    receipts=[json.loads(l) for l in (directory/'run.jsonl').read_text().splitlines()]
    results={}
    for (k,f,u),r in zip(plan(),receipts,strict=True):
        try:
            require(r['key']==k and r['input']==f and not r.get('error'),str(r))
            data=(BASE/'inputs'/(f+'.tsv')).read_bytes()
            require(r['input_sha256']==seal['files'][f]['sha256']==hashlib.sha256(data).hexdigest(),'input hash')
            with gzip.open(directory/(k+'.jsonl.gz'),'rb') as g:raw=g.read()
            require(r['stdout_sha256']==hashlib.sha256(raw).hexdigest(),'output hash')
            if k.startswith('reject-'):
                require(r['exit']==1 and r['stderr'].startswith('hbf_detailed_read: '),'wrong rejection')
                results[k]=r['stderr'].strip()
            else:
                require(r['exit']==0,r['stderr'])
                rows=[json.loads(l) for l in raw.splitlines()]
                results[k]=evaluate(rows,data,{**PROFILE,**u})
                if k=='same-bank-parallel':
                    base=rows
                    caught=[]
                    for kind,field in [('beat','token'),('core','start_ps'),('sense-finish','row'),
                                       ('decode-ready','at_ps'),('summary','useful_bytes'),
                                       ('accepted','axi'),('response-issue','egress_bytes')]:
                        i=next(i for i,v in enumerate(base) if v['kind']==kind)
                        changed=list(base)
                        changed[i]={**base[i],field:base[i][field]+1}
                        try:evaluate(changed,data,{**PROFILE,**u})
                        except AssertionError:caught.append([kind,field])
                        else:raise AssertionError('missed mutation '+kind)
                    results['mutations']=caught
        except Exception as e:
            print(k,traceback.format_exc(),file=sys.stderr)
            results[k]=dict(error=repr(e))
    if any(isinstance(v,dict) and 'error' in v for v in results.values()):
        print(json.dumps(results,indent=2))
        raise SystemExit(1)
    assert results['serial-groups']['t_ps']>results['new-pages']['t_ps']
    assert results['same-bank-parallel']['high']['owned']>results['same-bank-strict']['high']['owned']
    assert results['fifo']['senses']==results['fifo-split']['senses']
    assert results['port-limit']['high']['ids']==16
    assert results['warm-last']['senses']==0
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    subprocess.run([sys.executable,'-B','-S',str(BASE/'seal.py')],stdout=subprocess.DEVNULL,check=True)
    if len(sys.argv)==3:
        run((ROOT/sys.argv[2]).resolve(),sys.argv[1])
    check(sys.argv[1])
