"""Analyze each held-out BANG run at its actual per-wave request boundaries."""
import argparse
import csv
import hashlib
import json
import mmap
from pathlib import Path
import re
import sys

import numpy as np

ROOT=Path('build/tier30/graph')
DATA=Path('build/laion-ivf')
N=30_000_000
B=4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'graph'))
from timeline import replay
INVALID = 0xffffffff
_verified_distances = {}


def verify_answers(answers, parent_rows, q):
    # Check all returned IDs against the exact FP64 cutoff on each query's
    # actual expanded frontier, including LAION's duplicate FP16 vectors.
    raw=np.memmap(DATA/'scale/data/30m.f16',dtype='f2',mode='r',shape=(N,512))
    raw._mmap.madvise(mmap.MADV_RANDOM)
    fixture=Path('/dev/shm/anns-hbf-laion30.fixture')
    cached=None
    if fixture.exists():
        cache=np.memmap(fixture,mode='r',dtype='u1')
        cached=np.ndarray((N//3,3,512),'f2',buffer=cache,strides=(4096,1284,2))
        present=np.ndarray((N//3,),'u4',buffer=cache,offset=1024,strides=(4096,))
    max_excess=0.
    for batch,rows in enumerate(parent_rows):
        for lane in range(B):
            i=batch*B+lane
            nodes=rows[:,lane]
            nodes=np.unique(nodes[nodes!=INVALID])
            pred=answers[i]
            assert len(nodes)>=10 and len(np.unique(pred))==10 and np.isin(pred,nodes).all()
            memo=_verified_distances.setdefault(i,{})
            missing=np.asarray([node for node in nodes if node not in memo],dtype='i8')
            if len(missing):
                if cached is None:
                    vectors=raw[missing]
                else:
                    hits=present[missing//3]==64
                    vectors=cached[missing//3,missing%3]
                    vectors[~hits]=raw[missing[~hits]]
                delta=vectors.astype('f8')-q[i].astype('f8')
                memo.update(zip(missing,np.einsum('ij,ij->i',delta,delta)))
            d=np.fromiter((memo[v] for v in nodes),'f8',count=len(nodes))
            ds=d[np.searchsorted(nodes,pred)]
            max_excess=max(max_excess,float(ds.max()-np.partition(d,9)[9]))
            assert np.max(ds[:-1]-ds[1:]) < 2e-5
    if max_excess>2e-5:
        raise AssertionError(f'exact rerank distance gap {max_excess}')
    return max_excess


def parse(path,check=True):
    group,variant,L,rep=re.fullmatch(r'(test|cal)(224)?\.L(\d+)\.r(\d+)\.m2\.ok',path.name).groups()
    L,rep=int(L),int(rep)
    pq=224 if variant else 128
    stem=path.name[:-3]
    source=lambda ext: ROOT/(stem+ext)
    spans=np.fromfile(source('.spans'),dtype='<i8').reshape(-1,2)
    n=len(spans)*B
    assert n>0 and (group!='test' or n==1024)
    physical=np.loadtxt(source('.timing'),ndmin=1)
    cuts=np.fromfile(source('.cuts'),dtype='<i8').reshape(-1,7)
    assert np.all(((cuts[:,3:]>=0)&(cuts[:,3:]<N))|(cuts[:,3:]==-1))
    ids=np.fromfile(source('.ids'),dtype='<u8').reshape(n,10)
    assert np.all(ids<N) and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    if group=='test':
        q=np.load(DATA/'graph-v1/query.npy',mmap_mode='r')[:n]
        gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[256:256+n]
    else:
        q=np.load(DATA/'data/query.npy',mmap_mode='r')[128:128+n]
        gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[:n]
    h=(ids[:,:,None]==gt[:,None,:]).any(1).sum(axis=1)
    t,gpu,reads,fixture,trace=replay(spans,cuts)
    np.testing.assert_allclose(physical,fixture+gpu,atol=0.0001,rtol=1.e-5)
    elapsed=t.sum()
    sw=t-gpu
    assert np.all(sw>=-0.0001)
    # Batch coalescing and multiple rounds can share a physical page. The
    # physical page credit is split equally among the distinct query owners
    # that hit that page in the batch; counts before sharing are kept too.
    logical,credit,per_query_rounds,rounds,cold_rounds,ready=[],[],[],[],[],[]
    for band in trace:
        node_pages=[np.unique(a[a!=INVALID]//3) for a in band.T]
        flat,inverse,count=np.unique(np.concatenate(node_pages),return_inverse=True,return_counts=True)
        logical.extend([len(x) for x in node_pages])
        at=0
        for lane,chunk in enumerate(node_pages):
            credit.append(np.sum(1/count[inverse[at:at+len(chunk)]]))
            at+=len(chunk)
            per_query_rounds.append(np.count_nonzero(band[:,lane]!=INVALID))
        cached=set()
        row_rounds=cold=0
        for row in band:
            real={int(x)//3 for x in row if x!=INVALID}
            row_rounds+=bool(real)
            newly=real-cached
            if newly:
                ready.append(len(newly))
                cold+=1
                cached.update(newly)
        assert len(cached)==len(flat)
        rounds.append(row_rounds)
        cold_rounds.append(cold)
    assert abs(np.sum(credit)-reads.sum())<1e-5
    m=re.search(r'device_used_bytes (\d+)',source('.log').read_text())
    peak=int(m.group(1))
    assert peak<=7*(1<<30)
    err=verify_answers(ids,trace,q) if check else None
    np.savez_compressed(source('.summary.npz'),hits=h,answers=ids,service_ms=t,gpu_sw_ms=gpu,
        wait_ms=sw,pages_batch=reads,logical_pages_query=logical,physical_pages_query=credit,
        query_expansions=per_query_rounds,rounds=rounds,cold_rounds=cold_rounds,ready=ready,
        fixture_ms=fixture,physical_wall_ms=physical)
    record=dict(setting=f'PQ{pq},L={L}',pq_bytes=pq,variant='BANG (global ACE/CAGRA graph)',L=L,repeat=rep,
        queries=n,batch=B,inflight_batches=1,recall=h.sum()/(10*n),qps=1000*n/elapsed,
        pages_q=reads.sum()/n,rounds=np.mean(rounds),wait_ms=sw.mean(),gpu_ms=gpu.mean(),
        mean_ms=t.mean(),p99_ms=np.percentile(t,99),cold_rounds=np.mean(cold_rounds),
        logical_pages_q=np.mean(logical),expanded_q=np.mean(per_query_rounds),
        mean_ready_new_pages=np.mean(ready),peak_ready_new_pages=max(ready),
        host_fixture_ms=fixture.mean(),effective_GBs=reads.sum()*4096/(elapsed*1.e6),
        observed_gpu_used_bytes=peak,exact_fp64_max_excess=err,
        gt_sha256=hashlib.sha256(np.ascontiguousarray(gt).tobytes()).hexdigest())
    source('.summary.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def combine(group,quiet_preferred=False):
    collected=sorted(ROOT.glob(group+'*.L*.m2.summary.json'))
    cases={}
    for p in collected:
        value=json.loads(p.read_text())
        cases.setdefault((value['pq_bytes'],value['L']),[]).append((value,np.load(p.with_suffix('.npz'))))
    result=[]
    for _,parts in sorted(cases.items()):
        measured=sorted(v['repeat'] for v,_ in parts)
        quiet=[part for part in parts if part[0]['repeat']>=3]
        if quiet_preferred and len(quiet)>=2:
            parts=quiet
        samples=[v for v,a in parts]
        r=samples[0].copy()
        n=sum(s['queries'] for s in samples)
        total=np.concatenate([a['service_ms'] for _,a in parts])
        for name in ('gpu_ms','wait_ms','rounds','cold_rounds','effective_GBs','logical_pages_q','expanded_q','mean_ready_new_pages','pages_q'):
            r[name]=np.mean([s[name] for s in samples])
        r.update(repeat=len(samples),queries=samples[0]['queries'],total_query_executions=n,
            recall=sum(a['hits'].sum() for _,a in parts)/(10*n),qps=1000*n/total.sum(),
            mean_ms=total.mean(),p99_ms=np.percentile(total,99),
            qps_min=min(s['qps'] for s in samples),qps_max=max(s['qps'] for s in samples),
            observed_gpu_used_bytes=max(s['observed_gpu_used_bytes'] for s in samples))
        reference=np.sort(parts[0][1]['answers'],axis=1)
        r['available_repetitions']=' '.join(map(str,measured))
        r['included_repetitions']=' '.join(str(v['repeat']) for v,_ in parts)
        r['queries_with_repeat_id_set_change']=int(sum(np.any(np.sort(a['answers'],axis=1)!=reference,axis=1).sum()
                for _,a in parts[1:]))
        r['recall_min']=min(s['recall'] for s in samples)
        r['recall_max']=max(s['recall'] for s in samples)
        r['effective_GBs']=r['qps']*r['pages_q']*4096/1e9
        if r['exact_fp64_max_excess'] is not None:
            r['exact_fp64_max_excess']=max(s['exact_fp64_max_excess'] for s in samples)
        result.append(r)
    dest=ROOT/('frontier.csv' if group=='test' else 'calibration.csv')
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader();writer.writerows(result)
    tmp.replace(dest)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=['cal','test'])
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--quiet-preferred',action='store_true')
    args=parser.parse_args()
    for ok in sorted(ROOT.glob(f'{args.group}*.L*.m2.ok')):
        dest=ok.with_suffix('.summary.json')
        if args.fresh or not dest.exists() or dest.stat().st_mtime_ns < max(ok.stat().st_mtime_ns,Path(__file__).stat().st_mtime_ns):
            row=parse(ok,check=args.group=='test')
            print(row['setting'], row['repeat'],row['recall'],row['qps'],flush=True)
    rows=combine(args.group,args.quiet_preferred)
    print('complete',len(rows),flush=True)
