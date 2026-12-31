"""Verify the archived dense width-100 workload and export its original SQ and GPU fees.
The archive is data only. No foreign scripts, pickle payloads or simulator code are executed.
"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256, file_digest
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import traceback
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
ROOT = E.parents[1]
CFG = HERE/'contract.json'
C = json.loads(CFG.read_text())
G, HZ = C['slot_pages'], C['ticks_per_ms']
FIELDS = 'rep batch group pages front_ticks pre_ticks free_ticks busy_ticks post_ticks'.split()


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def fingerprint(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def rel(path):
    return str(path.relative_to(ROOT))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def ticks(ms):
    assert ms>=0
    return math.floor(ms*HZ+.5)


def expand(sq):
    page, size, head, dest = sq.astype(np.int64).T
    assert np.all(page>=0) and np.all(head>=0) and np.all(dest>=0)
    assert np.all((size>0)&(size<=100)&(page//100==(page+size-1)//100))
    off=size.cumsum()-size
    delta=np.arange(size.sum())-np.repeat(off,size)
    return tuple((np.repeat(col,size)+delta).astype('<u4') for col in (page,dest))


def export(raw, src):
    versions={}
    def checked(name, filename, ref=False):
        run=src/'experiments'/C['reference_experiment' if ref else 'source_experiment']/'results'/name
        meta=json.loads((run/'run.json').read_bytes())
        assert meta['status']=='completed' and meta['exit_code']==0 and meta['run_id']==name
        p=run/'raw'/filename
        key=str(p.relative_to(src))
        assert sha(p)==meta['raw_sha256'][key], key
        versions[key]=meta['raw_sha256'][key]
        versions[str((run/'run.json').relative_to(src))]=sha(run/'run.json')
        return p
    def paid(name):
        return checked(C['source_run'],name)
    inputs=json.loads(paid('inputs.json').read_bytes())
    for name, digest in inputs.items():
        other=src/Path(name).relative_to(C['source_tree'])
        assert checked(other.parent.parent.name, other.name)==other
        assert versions[str(other.relative_to(src))]==digest
    sheets=np.load(checked('design-l2range-001','fees.npz'))
    archive=np.load(paid('timeline.npz'))
    batches=read(paid('batches.csv'))
    papers=read(paid('summary.csv'))
    sq_audit=read(checked('audit-001','geometry.csv',True))
    whole=read(checked('guard-clock-001','summary.csv',True))
    front={int(r['b']):r for r in read(checked('host-front-001','checks.csv')) if r['mode']=='plain'}
    with np.load(checked('design-layout-001','ranges.npz')) as layout:
        start=layout['start_slot'].ravel().astype('i8')
        length=layout['count'].ravel().astype('i8')
        heads=len(layout['heads'])
        assert 2*heads==len(length)==len(start)
    image=np.memmap(checked('design-layout-001','rows.i32'),'<i4','r').reshape(-1,4)
    ranks=np.load(checked('host-routegemm-002','ranks.npz'))
    answers=np.load(checked('host-rangescore-001','answers.npz'))
    truth=ROOT/C['truth']
    assert sha(truth)==C['truth_sha256']
    gt=np.load(truth)[256:1280]
    assert gt.shape==(1024,10)
    keys_by_batch=[]
    pieces={}
    charges, details, summary = [],[],[]
    for rep in (0,1):
        key=f"{C['mode']}_{rep}"
        prefix=f'plain_w16384_{rep}'
        m=sheets[prefix+'_meta']
        w=sheets[prefix+'_work']
        assert m.shape==(16,10) and w.shape==(32,6) and np.all(m[:,5:7]==0)
        extra={int(r['b']):float(r['extra_ms']) for r in batches if r['key']==key}
        old=next(r for r in papers if r['key']==key)
        check=next(r for r in whole if int(r['rep'])==rep and r['scenario']=='whole')
        tl=archive[key]
        assert tl.shape==(32,26)
        pages_all, hits_all, useful, pair_count=0,0,0,0
        with (raw/f'pages{rep}.u32').open('xb') as pf, (raw/f'dest{rep}.u32').open('xb') as df:
            for k in range(16):
                b=k+16*rep
                counts=front[b]
                assert (int(counts['p']),int(counts['s']))==(93,38)
                audited=sq_audit[b]
                assert int(audited['b'])==b
                n=int(counts['pages'])
                assert tuple(m[k,[0,1,2,3,9]])==(b,n,n*4,pages_all,k*2)
                age=ticks(m[k,4]+extra[b])
                rank=ranks[f'p{rep}'][64*k:64*k+64]
                owners=np.concatenate([np.bincount(rank[:,:cut].ravel(),minlength=heads) for cut in (93,38)])
                with np.load(checked('host-tilegraph-001',f'sq-{b:02}.npz')) as z:
                    parts=[z[f'plain_{j}_100'] for j in (0,1)]
                commands=np.concatenate(parts)
                p,d=expand(commands)
                assert n==len(p)==int(audited['pages'])
                assert len(commands)==int(audited['tiles'])
                assert np.max(p)<len(image)
                assert fingerprint(p)==audited['page_sha'] and fingerprint(d)==audited['destination_sha']
                assert fingerprint(commands)==audited['sq_sha']
                assert np.array_equal(np.sort(d),np.arange(n))
                assert np.all(np.diff(p[np.argsort(d)].astype('i8'))>0)
                p.tofile(pf);d.tofile(df)
                pages_all+=n
                l,num,h,_=commands.astype('i8').T
                valid=np.minimum(4*num,start[h]+length[h]-4*l)
                assert np.all(4*l>=start[h]) and np.all(valid>4*(num-1)) and np.all(owners[h]>0)
                pairs=int(valid@owners[h])
                rows=image[p].ravel()
                good=rows[rows>=0]
                distinct=len(np.unique(good))
                assert len(good)==int(valid.sum())
                for field,value in [('pairs',pairs),('active_rows',len(good)),('unique',distinct)]:
                    assert int(counts[field])==int(audited[field])==value
                useful+=1024*distinct
                pair_count+=pairs
                keys=answers[f'plain{b:02}']
                assert keys.shape==(64,10) and np.all(keys[:,1:]>keys[:,:-1])
                assert fingerprint(keys)==audited['answer_sha']
                ids=keys.astype('<u4')
                assert (ids<30000000).all() and all(len(set(x))==10 for x in ids)
                hits=sum(len(set(q)&set(t)) for q,t in zip(ids,gt[64*k:64*k+64],strict=True))
                assert hits==int(audited['hits'])
                hits_all+=hits
                keys_by_batch.append(keys)
                for j,part in enumerate(parts):
                    pages=min(G,n-j*G)
                    assert part.dtype==np.dtype('<i4') and int(part[:,1].sum())==pages
                    sl=d[j*G:j*G+pages]
                    assert np.min(sl)==j*G and np.max(sl)==j*G+pages-1
                    pieces[f'sq-{b:02}-{j}']=part
                    f=w[2*k+j]
                    pre=ticks(f[0]+f[3]);free=ticks(f[1]);busy=max(free,ticks(f[4]));post=ticks(f[2])
                    z,=tl[(tl[:,0]==b)&(tl[:,1]==j)]
                    assert int(z[14])==pages and int(z[15])==4*pages
                    assert (ticks(z[4])-ticks(z[3]),ticks(z[8])-ticks(z[7]),ticks(z[16]),ticks(z[17]),ticks(z[10])-ticks(z[9]))==(age,pre,free,busy,post)
                    charges.append((rep,k,j,pages,age if j==0 else 0,pre,free,busy,post))
                details.append(dict(rep=rep,batch=k,pages=n,hits=hits,active_rows=len(good),
                    useful_B=distinct*1024,pairs=pairs,tiles=len(commands),sq_sha=fingerprint(commands),
                    page_sha=fingerprint(p),destination_sha=fingerprint(d),answer_sha=fingerprint(keys)))
        order=sha(raw/f'pages{rep}.u32')
        assert order==C['order_sha256'][rep]==check['order_sha256']
        assert pages_all==C['pages_per_pass']==int(check['pages'])
        assert hits_all==int(old['hits'])==int(check['hits'])==C['hits_per_pass']
        assert useful==C['useful_bytes_per_pass']
        wall=float(tl[:,10].max()-tl[:,2].min())
        qps=1024*1000/wall
        assert all(math.isclose(qps,v,rel_tol=1e-14) for v in (float(check['qps']),float(old['qps']),C['baseline_qps'][rep]))
        summary.append(dict(rep=rep,pages=pages_all,useful_B=useful,pairs=pair_count,hits=hits_all,
             queries=1024,recall_at_10=hits_all/10240,page_sha=order,dest_sha=sha(raw/f'dest{rep}.u32'),
             baseline_wall_ms=wall,baseline_qps=qps))
    assert np.array_equal(keys_by_batch[:16],keys_by_batch[16:])
    with (raw/'fees.csv').open('x',newline='') as stream:
        wr=csv.writer(stream,lineterminator='\n')
        wr.writerow(FIELDS);wr.writerows(charges)
    with (raw/'sq.npz').open('xb') as f:
        np.savez_compressed(f,**pieces)
    write(raw/'source_hashes.json',versions)
    write(raw/'batches.json',details)
    write(raw/'baseline.json',summary)
    print(json.dumps(summary,indent=2))


def main():
    assert __debug__
    cli=argparse.ArgumentParser()
    cli.add_argument('name')
    cli.add_argument('--tree',type=Path,default=Path(C['source_tree']))
    args=cli.parse_args()
    assert re.fullmatch('input-[0-9]{3}',args.name) and Path.cwd()==ROOT
    folder=E/'results'/args.name
    folder.mkdir()
    raw=folder/'raw'; raw.mkdir()
    cfg=dict(run_id=args.name,experiment_id='E038',created_at=now(),started_at=now(),status='running',
        exit_code=1,command=shlex.join([sys.executable,*sys.argv]),working_directory=str(ROOT),
        config_paths=[rel(CFG)],source_versions=dict(script=sha(Path(__file__)),contract=sha(CFG),
        source_tree=str(args.tree),git=subprocess.check_output(['git','-C',args.tree,'rev-parse','HEAD'],text=True).strip()),
        dataset=dict(source=C['source_run'],target=C['mode'],batches=32),
        environment=dict(os=platform.platform(),python=platform.python_version(),numpy=np.__version__,gpu_ids=[],cpu_threads=1),
        raw_paths=[],notes="Data conversion and audit only. No other checkout's scripts or simulation clocks were executed.")
    def save():
        write(folder/'run.json',cfg)
    save()
    try:
        export(raw,args.tree)
        cfg.update(status='completed',exit_code=0)
    except BaseException:
        cfg.update(status='failed',notes=traceback.format_exc())
        raise
    finally:
        cfg.update(finished_at=now(),raw_paths=[rel(p) for p in sorted(raw.iterdir())],
                   raw_sha256={rel(p):sha(p) for p in sorted(raw.iterdir())})
        save()


if __name__=='__main__':
    main()
