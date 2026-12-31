"""Compare a static full-page prefix to an independently executed normal detailed trace."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
INPUT=HERE.parent/'results/input-001/raw'
REFERENCE=ROOT/'build-e038-driver/hbf_detailed_read'
FUSED=ROOT/'build-e038/anns_sg3_replay'
LOCK='/tmp/anns-hbf-e031-cpu.lock'
FIELDS='id page offer handoff accepted sense media finish decode egress response done axi'.split()
STAGES={'accepted':'accepted','sense-issue':'sense','sense-media-finish':'media',
        'sense-finish':'finish','decode-ready':'decode','egress-ready':'egress',
        'response-issue':'response','delivered':'done'}
T=180


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def cases():
    for tr in (2,3,4):
        for hard in (0,1):
            yield 'sq0-t%d-g%d'%(tr,hard),0,tr,hard,4096
    yield 'sq1-t2-g0',1,2,0,4096
    # Every request in this file targets channel 0, cycling planes and banks.
    yield 'port',0,2,0,[i*16 for i in range(384)]
    for hard in (0,1):
        yield f'bank-g{hard}',0,2,hard,[i*256 for i in range(96)]
    yield 'cache',0,2,0,[x*2048 for x in (0,1,0,2,1,0,1,2,0,3,3,0)]
    # i=2034 -> 2034 ns after i=0. Its acceptance collides with the
    # first read's bank release at 2000 ns + 32 ns + 2 ns after acceptance.
    filler=[16*(i//15)+1+i%15 for i in range(2032)]
    yield 'tie',0,2,0,[0,2048,*filler,4096,0]
    yield 'mixed',0,3,0,[((i*37)%113)*16+(i%8 if i%4==0 else 2) for i in range(512)]
    yield 'last',0,4,1,[2**27-1,0,2**27-2049,2**27-1]


def raw_pages(source,rep,n):
    with (source/f'pages{rep}.u32').open('rb') as f:
        return list(struct.unpack(f'<{n}I',f.read(n*4)))


def table(path):
    with path.open(newline='') as src:
        reader=csv.DictReader(src)
        assert reader.fieldnames==FIELDS,reader.fieldnames
        return [{k:int(x) for k,x in r.items()} for r in reader]


def physical(p):
    d,h=divmod(p,16)
    return 16*(128*(d//128)+32*(d%4)+(d%16)//4+4*(d//16%8))+h


def normal_events(path,pages,offers,tr,hard):
    commands={}
    actual=[{} for _ in pages]
    ids=defaultdict(set)
    ingress=Counter()
    beat=Counter()
    sectors=Counter()
    peak_in=peak_out=peak_id=0
    headers=Counter()
    completed=set()
    with gzip.open(path,'rb') as f:
        for line in f:
            r=json.loads(line)
            k=r['kind']
            headers[k]+=1
            if k=='config':
                assert r['profile']=='sk-hynix-3tb' and r['channels']==16 and r['qd']==20000
                assert r['serial_bank']==hard and r['tr_ps']==tr*10**6 and r['timed']
                assert r['anns_dlu']==r['preloaded']==1 and r['warm']==0
                assert r['egress_entries']==8 and r['egress_bytes']==32768
                continue
            if k=='summary':
                summary=r
                continue
            if k=='core': continue
            if k=='handoff':
                assert r['attempt'] not in commands
                commands[r['attempt']]=r['id']
            i=r.get('id') or commands[r['attempt']]
            row=actual[i-1]
            page=pages[i-1]
            ch=page%16
            t=r['at_ps']
            if 'ch' in r: assert r['ch']==ch
            if k=='submit':
                assert not row and r['logical_page']==page and r['page']==physical(page)
                assert r['count64']==64 and r['first64']==0 and r['not_before_ps']==offers[i-1]
                row.update(id=i,page=page,offer=r['not_before_ps'])
            elif k=='handoff':
                assert r['axi'] not in ids[ch] and r['addr']==physical(page)*4096 and r['bytes']==4096
                ids[ch].add(r['axi'])
                ingress[ch]+=1
                peak_in=max(peak_in,ingress[ch])
                peak_id=max(peak_id,len(ids[ch]))
                assert peak_in<=16 and peak_id<=128
                row.update(handoff=t,axi=r['axi'])
            elif k in STAGES:
                field=STAGES[k]
                assert field not in row
                row[field]=t
                if k=='accepted':
                    ingress[ch]-=1
                    assert ingress[ch]>=0 and t==row['handoff']+23063
                if k=='egress-ready':
                    peak_out=max(peak_out,r['egress_entries'])
                    assert peak_out<=8
                if k=='sense-media-finish': assert t==row['sense']+tr*10**6
                if k=='delivered':
                    assert beat[i]==64 and t==row['response']+24334
            elif k=='beat':
                assert beat[i]==r['index'] and r['token']==physical(page)*64+beat[i]+1
                beat[i]+=1
                assert t==row['response']+3000+(beat[i]*64000+191)//192
            elif k=='sector':
                assert r['token']==physical(page)*64+sectors[i]+1
                sectors[i]+=1
            elif k=='response':
                assert row['axi']==r['axi'] and row['done']==t
                ids[ch].remove(r['axi'])
            elif k=='complete':
                assert i not in completed and row['done']==t and beat[i]==sectors[i]==64
                completed.add(i)
    assert len(commands)==len(completed)==len(pages)
    assert not any(ids.values()) and not any(ingress.values())
    assert summary['drained'] and summary['elapsed_ps']==max(x['done'] for x in actual)
    assert summary['senses']==headers['sense-issue']==headers['sense-finish']==headers['core']
    assert summary['cache_hits']==headers['cache-hit'] and summary['peak_port']==peak_id
    assert summary['useful_bytes']==len(pages)*4096 and summary['beats']==64*len(pages)
    for row in actual:
        if 'sense' not in row:
            row.update(sense=0,media=0,finish=0)
        assert set(row)==set(FIELDS)
    return actual,dict(peak_ingress=peak_in,peak_egress=peak_out,peak_port=peak_id,
                       peak_accepted=summary['peak_accepted'],core_busy_ps=summary['core_busy_ps'],
                       core_wait_ps=summary['core_wait_ps'],link_busy_ps=summary['link_busy_ps'],
                       max_link_ps=summary['max_link_ps'],
                       peak_senses=summary['peak_sensing'],senses=summary['senses'],hits=summary['cache_hits'],
                       start=offers[0],elapsed_ps=summary['elapsed_ps'],beats=summary['beats'])


def run_child(d,name,argv,data):
    out=d/(name+'.stdout.gz')
    save(d/(name+'.argv.json'),list(map(str,argv)))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:
        p=subprocess.run(argv,input=data,capture_output=True,timeout=T,env=env)
        code,stdout,stderr=p.returncode,p.stdout,p.stderr
    except subprocess.TimeoutExpired as exc:
        code,stdout,stderr=124,exc.stdout or b'',exc.stderr or b''
    with gzip.open(out,'xb',compresslevel=1) as f:
        f.write(stdout)
    (d/(name+'.stderr')).write_bytes(stderr)
    if code: raise RuntimeError((name,code,stderr[-1000:]))
    return out


def compare(d,pages,other,ref,tr,hard):
    log,metrics=normal_events(ref,pages,[x['offer'] for x in other],tr,hard)
    with (d/'reference.csv').open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        wr.writeheader()
        wr.writerows(log)
    mismatches=[]
    errors=Counter()
    for a,b in zip(log,other,strict=True):
        bad=[k for k in FIELDS if a[k]!=b[k]]
        if bad:
            errors.update(bad)
            mismatches.append(dict(id=a['id'],fields=bad,reference=a,candidate=b))
    if mismatches: save(d/'differences.json',mismatches)
    duplicates=lambda values:len(values)-len(set(values))
    # The host receiving FIFO takes 4096 one-third-ps ticks per completed
    # page. This comparison is specific to a single, unscored prefix.
    sink=0
    for r in sorted(log,key=lambda v:v['done']):
        sink=max(sink,3*r['done'])+4096
    stats=json.loads((d/'candidate/stats.json').read_text())
    expected={k:metrics[k] for k in ('senses','peak_port','peak_accepted','peak_ingress','peak_egress',
                                     'core_busy_ps','core_wait_ps','link_busy_ps','max_link_ps')}
    expected.update(wall_ticks=sink,rx_ticks=4096*len(pages),delivered=len(pages),
                    cache_hits=metrics['hits'],pages=len(pages),drained=True)
    extra={k:[v,stats.get(k)] for k,v in expected.items() if stats.get(k)!=v}
    metrics.update(pages=len(pages),wrong_pages=len(mismatches),differences=dict(errors),
                   other_differences=extra,
                   simultaneous_accept_finish=len({r['accepted'] for r in log}&{r['finish'] for r in log if r['sense']}),
                   simultaneous_delivery=duplicates([r['done'] for r in log]))
    return metrics


def one(d,name,rep,tr,hard,arg):
    d.mkdir()
    if isinstance(arg,int):
        src=INPUT
        n=arg
    else:
        n=len(arg)
        src=d/'input'
        src.mkdir()
        shutil.copyfile(INPUT/'fees.csv',src/'fees.csv')
        (src/'pages0.u32').write_bytes(struct.pack(f'<{n}I',*arg))
    pages=raw_pages(src,rep,n)
    out=d/'candidate'
    cmd=[FUSED,src,str(rep),str(tr),str(hard),out,str(n)]
    with open(LOCK,'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run_child(d,'candidate',cmd,b'')
        other=sorted(table(out/'trace.csv'),key=lambda r:r['id'])
        assert [r['id'] for r in other]==list(range(1,n+1))
        assert [r['page'] for r in other]==pages
        with (src/'fees.csv').open() as f:
            front=int(next(x for x in csv.DictReader(f) if int(x['rep'])==rep)['front_ticks'])
        assert [r['offer'] for r in other]==[(front+3000*i+2)//3 for i in range(n)]
        data=''.join(f"{p} 0 64 {r['offer']}\n" for p,r in zip(pages,other,strict=True)).encode()
        with gzip.open(d/'input.tsv.gz','xb') as f:
            f.write(data)
        ref=run_child(d,'normal',[REFERENCE,'--profile','sk-hynix-3tb','--anns-dlu','1','--preloaded','1',
                       '--tr-ps',str(tr*10**6),'--serial-bank',str(hard),'--timed','1'],data)
    result=compare(d,pages,other,ref,tr,hard)
    if name=='port': assert result['peak_port']==128 and result['peak_ingress']==16
    if name=='cache': assert result['hits']>0
    if name=='tie': assert result['simultaneous_accept_finish']>0
    return result


def main(run,names):
    assert Path(run).name==run and run.startswith('parity-')
    target=HERE/run
    target.mkdir()
    raw=target/'raw'
    raw.mkdir()
    paths=[FUSED,REFERENCE,Path(__file__),HERE/'parity-plan.md',INPUT/'pages0.u32',INPUT/'pages1.u32',INPUT/'fees.csv']
    inputs=json.loads((HERE.parent/'input/input-001.json').read_text())['files']
    for p in paths[-3:]:
        assert digest(p)==inputs['raw/'+p.name]
    sha={str(p.relative_to(ROOT)):digest(p) for p in paths}
    meta=dict(run_id=run,experiment_id='E038',task='T135',started_at=now(),command=sys.argv,
              cpu_threads=1,gpu=0,lock=LOCK,timeout_s=T,sha256=sha,status='running',results={})
    save(target/'run.json',meta)
    shutil.copyfile(__file__,raw/'parity.py')
    if (ROOT/'src/anns_sg3_replay.cpp').exists():shutil.copyfile(ROOT/'src/anns_sg3_replay.cpp',raw/'anns_sg3_replay.cpp')
    selected=[x for x in cases() if not names or x[0] in names]
    assert selected and (not names or len(names)==len(selected))
    for opts in selected:
        label=opts[0]
        try:
            assert digest(FUSED)==sha[str(FUSED.relative_to(ROOT))]
            result=one(raw/label,*opts)
            result['status']='failed' if result['wrong_pages'] or result['other_differences'] else 'pass'
        except Exception:
            (raw/label/'failure.txt').write_text(traceback.format_exc())
            result={'status':'error'}
        print(label,result,flush=True)
        meta['results'][label]=result
        save(target/'run.json',meta)
    meta['status']='completed' if all(x['status']=='pass' for x in meta['results'].values()) else 'failed'
    meta['finished_at']=now()
    meta['exit_code']=int(meta['status']!='completed')
    save(target/'run.json',meta)
    with (target/'SHA256SUMS').open('x') as f:
        for p in sorted(raw.rglob('*')):
            if p.is_file():f.write(f'{digest(p)}  {p.relative_to(target)}\n')
    return meta['exit_code']


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('names',nargs='*')
    opts=parser.parse_args()
    sys.exit(main(opts.run,opts.names))
