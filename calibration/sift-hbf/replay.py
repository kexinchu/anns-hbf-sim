"""Run four fixed SIFT queries through resident reference and native HBF full-page reads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tests'))
from hbf_ftl_address_layout import AddressMedia,PAGE,trace_counts,sha256

QIDS=(0,1,2,3)
TIMING=(2,2,2_720_000,20_000_000,100_000_000,1)
THRESHOLD=262
def vec_file(path,dim,dtype):
    buf=np.memmap(path,dtype='<i4',mode='r').reshape(-1,dim+1)
    assert (buf[:,0]==dim).all()
    return buf[:,1:].view(dtype)


def score(v,q):
    # All SIFT descriptors are small integers so squared L2 is exact as int64.
    d=v.astype(np.int32)-q.astype(np.int32)
    return (d*d).sum(axis=1,dtype=np.int64)


def ivf(query,meta,get):
    centers,order,starts,compact=meta
    values=((centers-query)**2).sum(axis=1)
    cells=np.lexsort((np.arange(len(centers)),values))[:8]
    subset=np.concatenate([order[starts[c]:starts[c+1]] for c in cells])
    approx=score(compact[subset],query[::4])
    ids=subset[np.lexsort((subset,approx))[:256]]
    exact=get(ids)
    return ids[np.lexsort((ids,exact))[:10]].tolist(),dict(cells=cells.tolist(),list_entries=len(subset))


def graph_search(query,meta,get):
    entries,off,first=meta
    seen={first}
    expanded=set()
    ranked={first:int(get(np.array([first]))[0])}
    path=[]
    for _ in range(16):
        best=sorted(ranked,key=lambda i:(ranked[i],i))[:64]
        parents=[i for i in best if i not in expanded][:2]
        if not parents:break
        path.append(parents);expanded.update(parents)
        ids=set()
        for n in parents:
            pos=off[n]
            ids.update(map(int,entries[pos+1:off[n+1]]))
        ids=sorted(ids-seen)
        if ids:
            values=get(np.array(ids))
            ranked.update(zip(ids,map(int,values),strict=True));seen.update(ids)
    return sorted(ranked,key=lambda i:(ranked[i],i))[:10],dict(parents=path,visited=len(ranked))


def rpath(data,scratch):
    def load(n):return np.load(scratch/n,mmap_mode='r')
    metadata=json.loads((scratch/'metadata.json').read_text())
    return {'ivf':tuple(load(n) for n in ('centers.npy','by-cell.npy','starts.npy','routing32.npy')),
            'graph':(np.memmap(data/'index/sift',dtype='<u4',offset=24,mode='r'),
                load('graph-offsets.npy'),metadata['graph_start'])}


def ids_digest(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<u4').tobytes()).hexdigest()


def run(task):
    arm,x,args=task
    meta=rpath(args.data,args.scratch)[arm]
    method=ivf if arm=='ivf' else graph_search
    queries=vec_file(args.data/'sift_query.fvecs',128,'<f4')
    truth=vec_file(args.data/'sift_groundtruth.ivecs',100,'<i4')
    base=np.load(args.data/'sift_base.npy',mmap_mode='r')
    filename=f'{arm}-x{x}'
    ledger=args.out/(filename+'-pages.tsv.gz')
    results=[]
    with tempfile.TemporaryDirectory() as tmp, gzip.open(ledger,'wt') as log:
        trace=Path(tmp)/'events'
        log.write('qid\tround\tpage\toffered_ps\tsha256\n')
        with AddressMedia(args.server,(args.scratch/'full.pages',args.scratch/'full.payload'),
                          TIMING,x,x>0,trace) as media:
            initial_pool=media.inventory()
            for qid in QIDS:
                q=queries[qid]
                frontiers=[]
                def resident(ids):
                    frontiers.append(ids.copy())
                    return score(base[ids],q)
                reference,known=method(q,meta,resident)
                issued=returned=0
                begin=media.now
                stats0=media.counts()
                def from_hbf(ids):
                    nonlocal issued,returned
                    assert np.array_equal(ids,frontiers[issued])
                    pages=np.unique(ids//8)
                    tick=media.now
                    delivered=media.fetch_pages(pages.tolist(),0,PAGE)
                    for page,buf in delivered.items():
                        assert buf==base[page*8:(page+1)*8].tobytes()
                        log.write(f'{qid}\t{issued}\t{page}\t{tick}\t{hashlib.sha256(buf).hexdigest()}\n')
                    # Score directly from the returned bytes; the base map above is solely a verifier.
                    vectors=np.stack([np.frombuffer(delivered[int(i)//8],'<f4',128,offset=(int(i)%8)*512) for i in ids])
                    issued+=1;returned+=len(pages)
                    return score(vectors,q)
                answer,details=method(q,meta,from_hbf)
                assert (answer,details)==(reference,known) and issued==len(frontiers)
                stats=media.counts()
                hits=len(set(answer)&set(map(int,truth[qid,:10])))
                results.append(dict(qid=qid,answer=answer,official_top10=truth[qid,:10].tolist(),hits=hits,
                                    reference_match=True,groups=issued,page_returns=returned,
                                    foreground_service_ps=media.now-begin,begin_ps=begin,end_ps=media.now,
                                    copied_programs_completed=stats['programs']-stats0['programs'],
                                    frontier_digests=[ids_digest(ids) for ids in frontiers],**details))
            media.command('DRAIN')
            stats=media.counts();rd=media.physical_counts()
            pool=media.inventory()
            assert pool['reserved']==0
        phy,pressure=trace_counts(trace,x)
        assert phy==rd and stats['refreshes']==pressure['migration_commits']
        assert bool(stats['refreshes'])==bool(x)
        if x:assert rd['senses_above_x']==0 and rd['peak_per_erase_epoch']<=x
    checks=dict(arm=arm,threshold=x,initial_pool=initial_pool,final_pool=pool,results=results,ftl=stats,
                rd=rd,trace_audit=pressure,ledger=ledger.name,ledger_sha256=sha256(ledger),
                server_sha256=sha256(args.server),timing_ps=TIMING,recall_at_10=sum(r['hits'] for r in results)/40)
    (args.out/(filename+'.json')).write_text(json.dumps(checks,indent=2)+'\n')
    print(filename,stats['refreshes'],checks['recall_at_10'],[r['foreground_service_ps'] for r in results],flush=True)
    return checks


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('/home/kexin/DAC-2027-archive-20261211/data/sift'))
    ap.add_argument('--scratch',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-1m-check')
    ap.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/rolling_page_server-read-fault-pin')
    ap.add_argument('--out',type=Path,default=HERE)
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    plans=[(arm,x,args) for arm in ('ivf','graph') for x in (0,THRESHOLD)]
    with ProcessPoolExecutor(max_workers=args.jobs) as work:data=list(work.map(run,plans))
    meta=json.loads((args.scratch/'metadata.json').read_text())
    for off,on in zip(data[::2],data[1::2],strict=True):
        for a,b in zip(off['results'],on['results'],strict=True):
            assert all(a[k]==b[k] for k in ('answer','hits','groups','frontier_digests','page_returns'))
    source=dict(inputs=meta,data_path=str(args.data),qids=QIDS,source_storage='Full 125000-page 512000000-byte corpus, 8 unmodified FP32 vectors per physical 4KiB logical page',
                scope='Storage service time under serial demand groups; CPU compute and host submission time are excluded.',
                cases={f"{d['arm']}-x{d['threshold']}":dict(recall_at_10=d['recall_at_10'],refreshes=d['ftl']['refreshes'],
                    page_returns=sum(r['page_returns'] for r in d['results']),
                    query_service_ms=[r['foreground_service_ps']/1e9 for r in d['results']]) for d in data})
    (args.out/'result.json').write_text(json.dumps(source,indent=2)+'\n')
