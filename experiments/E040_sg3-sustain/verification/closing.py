"""Verify pressure controls and all compact ledgers against independent case audits."""
import argparse, csv, hashlib, json, math, statistics, zipfile
from pathlib import Path
import numpy as np
from baseline import HERE, BASE, ROOT, TICKS, digest
from sweep import RUN, load, verify_run

def check_pressure():
    folder=RUN/'gpu-pressure-001'
    verify_run(folder)
    raw=folder/'raw'
    s=load(raw/'summary.json')
    assert s['peak_bytes']<=7*2**30
    for k,h in (s['inputs'] | s['captured']).items():
        assert digest(ROOT/k)==h
    assert s['keys']==digest(raw/'group-keys.npy')
    cmd=np.memmap(BASE/'raw/input/commands0.bin','<u4','r').reshape(-1,4)
    sel=cmd[cmd[:,3]==2]
    assert len(sel)==s['score_pages']==172491
    pages=np.empty(len(sel),dtype=np.uint32)
    pages[sel[:,1]-524288]=sel[:,0]//64*16+sel[:,2]%16
    media=np.memmap(load(Path('/data/anns-hbf-e036/image-001/complete.json'))['path'],'u1','r').reshape(-1,4096)
    sha=hashlib.sha256()
    for i in range(0,len(pages),2048):
        sha.update(media[pages[i:i+2048]])
    assert sha.hexdigest()==s['payload_sha']
    with (raw/'pressure.csv').open() as f:records=list(csv.DictReader(f))
    assert len(records)==28 and len(s['modes'])==4 and s['repeats']==16
    out={}
    for key,fields in s['modes'].items():
        samples=[r for r in records if r['mode']==key]
        assert sorted(int(r['trial']) for r in samples)==list(range(-1,6))
        for row in samples:
            start,end=int(row['score_begin']),int(row['score_end'])
            qa=json.loads(row['queue_marks'])
            assert len(qa)==16 and (end>start)==(key!='queue')
            assert all((b>a)==(key!='score') for a,b in qa)
            assert all(b<=c for (_,b),(c,_) in zip(qa,qa[1:]))
            assert sum(max(0,min(b,end)-max(a,start)) for a,b in qa)==int(row['overlap_ns'])
        good=[r for r in samples if int(r['trial'])>=0]
        item={'intersection_trials':sum(int(r['overlap_ns'])>0 for r in good)}
        for col,info in fields.items():
            v=[float(r[col]) for r in good]
            for op,func in [('low',min),('high',max),('mean',statistics.mean),('median',statistics.median),('stdev',statistics.stdev)]:
                assert math.isclose(func(v),info[op],abs_tol=1e-8)
            item[col]=statistics.median(v)
        out[key]=item
    return dict(payload_sha256=sha.hexdigest(),score_pages=s['score_pages'],queue_pages=s['queue_pages'],peak=s['peak_bytes'],modes=out)

def check_gpu_bundle():
    home=HERE.parent/'gpu'
    receipts=home/'receipts-002.zip'
    report=load(home/'receipts-002.json')
    assert digest(receipts)==report['archive_sha256']
    cases=['gpu-001','gpu-002','gpu-pressure-001']+[f'gpu-trace-{i:03}' for i in range(1,5)]
    expected=[RUN/'refresh-001/run.json',home/'receipts.py']
    for case in cases:
        directory=RUN/case
        expected.append(directory/'run.json')
        expected.extend(f for f in (directory/'raw').rglob('*') if f.is_file() and f.name!='test')
    with zipfile.ZipFile(receipts) as archive:
        names=archive.namelist()
        assert len(names)==len(set(names))==report['members']
        assert set(names)=={str(p.relative_to(ROOT)) for p in expected}
        for n in names:
            assert archive.read(n)==(ROOT/n).read_bytes(),n
    signals=load(HERE/'media-002.json')['runs']
    values=[r for s in signals for r in s['cases']]
    assert len(values)==8 and report['trace_acks']==len(values)*11559448
    assert report['remapped']==sum(v['relocated'] for v in values)
    assert report['migrated_bytes']==len(values)*10*2048*4096
    assert report['gpu_runs']==len(cases)
    return report


def check_publication(label):
    source=HERE.parent/'analysis'/label
    prior=HERE.parent/'analysis/result-001'
    original=load(HERE/'closing-001.json')['ledger']['archive_sha256']
    assert digest(prior/'ledgers.zip')==original
    assert (source/'summary.csv').read_bytes()==(prior/'summary.csv').read_bytes()
    assert load(source/'pooled.json')['cases']==load(prior/'pooled.json')['cases']
    ledger=source/'ledgers.zip'
    p=load(source/'pooled.json')
    assert p['sha256']==digest(ledger)
    with zipfile.ZipFile(ledger) as z:
        files=z.namelist()
        assert len(set(files))==len(files)
        with zipfile.ZipFile(prior/'ledgers.zip') as old:
            assert set(old.namelist())==set(files)
            delta=[k for k in files if z.read(k)!=old.read(k)]
            assert delta==(['code/report.py'] if label=='result-002' else [])
        for name in files:
            if label=='result-001' and name=='code/report.py':
                continue  # Pinned to closing-001 by the original archive SHA above.
            path=RUN/name if '/raw/' in name or name.endswith('run.json') else HERE.parent/name
            assert z.read(name)==path.read_bytes(),name
    evid={r['case']:r for f in ('sweep-001','refresh-001') for r in load(HERE/(f+'.json'))['cases']}
    with (source/'summary.csv').open() as f:rec=list(csv.DictReader(f))
    assert len(rec)==len(evid)==26 and len(p['cases'])==13
    for r in rec:
        x=evid.pop(r['case']+'-r'+r['rep'])
        for col in ['ticks','qps','mean_ms','max_ms','slack_us','drain_ticks','drained_qps','remapped']:
            v=x.get(col,{'drain_ticks':x['ticks'],'drained_qps':x['qps'],'remapped':0}.get(col))
            assert abs(float(r[col])-v)<1e-6
        assert abs(float(r['wait_ms'])-x['parts']['wait']/3e9)<1e-9
        assert (r['timing_pass']=='True')==(x['meets_qps'] and x['mean_ms']<=10)
        for col,src in [('unfinished','backlog'),('pending_pages','pending'),('old_refs','refs')]:
            assert int(r[col])==x.get(src,0)
        assert int(r['moves'])==len(x.get('jobs',[]))
    for key,f in p['cases'].items():
        pair=[r for r in rec if r['case']==key]
        assert len(pair)==2
        assert f['meets_both_front_timings']==all(r['timing_pass']=='True' for r in pair)
        for col,t in [('qps','ticks'),('drained_qps','drain_ticks')]:
            assert f[col]==2048*TICKS/sum(int(r[t]) for r in pair)
    return dict(label=label,delta=delta,archive_sha256=p['sha256'],files=len(files),paired=len(p['cases']),records=len(rec))

if __name__=='__main__':
    if not __debug__:raise SystemExit(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('--publication',choices=['result-001','result-002'],default='result-002')
    args=parser.parse_args()
    print(json.dumps(dict(pressure=check_pressure(),ledger=check_publication(args.publication),
                          gpu_receipts=check_gpu_bundle()),indent=2))
