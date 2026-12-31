"""Re-audit all recorded complete pages, acquisition intervals, answers and GPU schedules."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from replay import HERE,REF,ROOT,ref


def verify(out,archive):
    base=np.load(archive/'data/base.npy',mmap_mode='r')
    truth=np.load(archive/'graph-v1/truth.npy',mmap_mode='r')
    spec,_=ref.inputs(archive,ROOT/'build/hbf-ftl-audit/laion-cuda-physical-verified',HERE.parent/'laion-cecc')
    hardware=json.loads((out/'cuda-prefix.json').read_text())
    measured_digest=ref.sha256(out/'cuda-prefix.json')
    required_modes=7
    assert len(hardware['measurements'])==required_modes
    assert all(len(rs)==hardware['repeats'] for rs in hardware['measurements'].values())
    names=[f'{order}-{lanes}lane-x{x}' for x in (0,261) for order,lanes in (
        ('ivf-first',2),('ivf-first',1),('graph-first',1))]
    names.extend(f'prefix-{m}-x{x}' for x in (0,261) for m in (
        'independent-warm','both','both-ivf-submit-first','two-host-workers'))
    summary={}
    for name in names:
        data=json.loads((out/(name+'.json')).read_text())
        samples=defaultdict(list)
        page_count=0
        with gzip.open(out/data['page_evidence'],'rt') as s:
            for r in csv.DictReader(s,delimiter='\t'):
                n,phase=r['query'],int(r['round'])
                p,ready,tag=map(int,(r['page'],r['ready_ps'],r['tag']))
                assert r['sha256']==hashlib.sha256(base[2*p:2*p+2]).hexdigest()
                samples[n,phase].append((p,ready,tag))
                page_count+=1
        assert page_count==data['checked_pages']==2192
        for n,d in data['queries'].items():
            for i,g in enumerate(d['timeline']):
                sample=samples[n,i]
                assert set(p for p,_,_ in sample)==set(spec[n]['groups'][i])
                assert len(sample)==g['pages'] and {v[2] for v in sample}=={g['tag']}
                times=[s[1] for s in sample]
                assert min(times)==g['first_page_ps'] and max(times)==g['last_page_ps']
                assert g['offered_ps']<=min(times)
            assert set(d['answer'])==set(truth[spec[n]['qid']]) and d['answer']==spec[n]['answer']
        assert data['maintenance']['refreshes']==(9 if data['threshold'] else 0)
        if name.startswith('prefix-'):
            assert data['first_prefix_evidence_sha256']==measured_digest
            for mode,idx in data['selected_sweep_observations'].items():
                observed=hardware['measurements'][mode][idx]
                for n,(_,end) in observed['intervals_us'].items():
                    assert data['first_hbf_offer_ps'][n]==round(end*1_000_000)
            for key,v in data['queries'].items():
                n='graph' if key==ref.GRAPH else 'ivf'
                assert v['timeline'][0]['offered_ps']==data['first_hbf_offer_ps'][n]
            waits={n:v['media_wait_ps'] for n,v in data['queries'].items()}
        else:
            schedule=data['gpu_schedule']
            for lane in range(data['lanes']):
                jobs=[j for j in schedule if j['lane']==lane]
                assert all(j['end_ps']==j['start_ps']+j['duration_ps'] for j in jobs)
                assert all(a['end_ps']<=b['start_ps'] for a,b in zip(jobs,jobs[1:]))
            for n,v in data['queries'].items():
                js=[j for j in schedule if j['query']==n]
                assert [j['duration_ps'] for j in js]==spec[n]['gpu_calls_ps']
                assert v['gpu_queue_wait_ps']==sum(j['start_ps']-j['release_ps'] for j in js)
                assert v['service_ps']+v['page_wait_ps']+v['gpu_queue_wait_ps']==v['response_ps']
            waits={n:v['page_wait_ps'] for n,v in data['queries'].items()}
        summary[name]=dict(response_ps={n:v['response_ps'] for n,v in data['queries'].items()},
                           hbf_wait_ps=waits,verified_pages=page_count,refreshes=data['maintenance']['refreshes'])
    return dict(rtx_prefix_observations=required_modes*hardware['repeats'],
                verified_returned_full_pages=sum(s['verified_pages'] for s in summary.values()),cases=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--archive',type=Path,default=ROOT/'build/laion-ivf')
    args=p.parse_args()
    d=verify(args.out,args.archive)
    (args.out/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d['verified_returned_full_pages'],d['rtx_prefix_observations'])
