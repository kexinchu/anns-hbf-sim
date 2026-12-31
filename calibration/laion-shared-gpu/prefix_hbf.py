"""Replay hardware-measured first-prefix completions against the native HBF service."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import tempfile
from pathlib import Path
import numpy as np
from replay import ROOT,REF,HERE,ref


def representative(rows):
    names=sorted(rows[0]['intervals_us'])
    timings=np.array([[r['intervals_us'][n][1] for n in names] for r in rows])
    medians=np.median(timings,axis=0)
    # Keep a measured pair intact, closest in largest absolute us deviation.
    row=int(np.argmin(np.max(abs(timings-medians),axis=1)))
    return dict(zip(names,map(lambda t:round(t*1_000_000),timings[row]),strict=True)),row


def run(task):
    mode,x,out,server,archive,image,metrics=task
    source=json.loads(metrics.read_text())['measurements']
    if mode=='independent-warm':
        timings={};indices={}
        for n in ('graph','ivf'):
            m='solo-'+n
            solo,r=representative(source[m])
            timings.update(solo)
            indices[m]=r
    else:
        timings,r=representative(source[mode])
        indices={mode:r}
    spec,_=ref.inputs(archive,ROOT/'build/hbf-ftl-audit/laion-cuda-physical-verified',HERE.parent/'laion-cecc')
    base=np.load(archive/'data/base.npy',mmap_mode='r')
    graph=np.load(archive/'graph-v1/graph.npy',mmap_mode='r')
    qs=np.load(archive/'graph-v1/query.npy',mmap_mode='r')
    truth=np.load(archive/'graph-v1/truth.npy',mmap_mode='r')
    queries={}
    for n,t in ((ref.GRAPH,timings['graph']),(ref.IVF,timings['ivf'])):
        d=spec[n]
        d['gaps'][0]=t
        queries[n]=ref.Query(n,0,d,qs[d['qid']],graph,truth[d['qid']])
    case=f'prefix-{mode}-x{x}'
    ledger=out/(case+'-pages.tsv.gz')
    with tempfile.TemporaryDirectory() as tmp:
        trace=Path(tmp)/'trace'
        with ref.AddressMedia(server,(image/'full.pages',image/'full.payload'),ref.TIMING,x,x>0,trace) as media:
            assert media.inventory()['live']==1984
            d=ref.drive(media,queries,base,ledger)
            media.command('DRAIN')
            d.update(rd=media.physical_counts(),maintenance=media.counts())
        phys,pressure=ref.trace_counts(trace,x)
        assert phys==d['rd'] and pressure['migration_commits']==d['maintenance']['refreshes']
    assert all(r['recall_at_10']==1 for r in d['queries'].values())
    d.update(selected_sweep_observations=indices,first_hbf_offer_ps=timings,
             first_prefix_evidence_sha256=ref.sha256(metrics),threshold=x,page_evidence=ledger.name,
             server_sha256=ref.sha256(server),continuation='isolated archived CUDA waits after first HBF group')
    (out/(case+'.json')).write_text(json.dumps(d,indent=2)+'\n')
    print(case,timings,{k:v['response_ps'] for k,v in d['queries'].items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,default=HERE/'cuda-prefix.json')
    parser.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/rolling_page_server-open-dec2ba91')
    parser.add_argument('--image',type=Path,default=ROOT/'build/hbf-ftl-audit/query-open-scratch')
    parser.add_argument('--archive',type=Path,default=ROOT/'build/laion-ivf')
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    assert ref.sha256(args.server)==json.loads((REF/'result.json').read_text())['binary_sha256']
    tasks=[(m,x,args.out,args.server,args.archive,args.image,args.metrics) for x in (0,261)
           for m in ('independent-warm','both','both-ivf-submit-first','two-host-workers')]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:list(pool.map(run,tasks))
