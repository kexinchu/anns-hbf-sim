"""Independent exact full-corpus SIFT truth and all four saved HBF page ledgers."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def check(data,folder):
    raw=np.memmap(data/'sift_base.fvecs',dtype='<i4',mode='r').reshape(1_000_000,129)
    query=np.memmap(data/'sift_query.fvecs',dtype='<i4',mode='r').reshape(10_000,129)
    original=np.memmap(data/'sift_groundtruth.ivecs',dtype='<i4',mode='r').reshape(10_000,101)
    summary=json.loads((folder/'result.json').read_text())
    assert summary['qids']==[0,1,2,3]
    ordered={}
    for qid in summary['qids']:
        q=query[qid,1:].view('<f4')
        exact=np.empty(len(raw),dtype='i4')
        for lo in range(0,len(raw),8192):
            half=raw[lo:lo+8192,1:].view('<f4')
            # Each coordinate has int-valued float32 representation.
            # uint descriptor L2 fits exactly in int32; float64 is a separate scorer here.
            delta=half.astype(np.float64)-q.astype(np.float64)
            exact[lo:lo+len(delta)]=np.einsum('ij,ij->i',delta,delta)
        reference=original[qid,1:101]
        k100=np.sort(exact,kind='stable')[:100]
        assert np.array_equal(exact[reference],k100) and np.unique(reference).size==100
        ordered[qid]=dict(full_scan_tenth_distance=int(k100[9]),
                          tie_at_tenth=int(np.count_nonzero(exact==k100[9])),
                          official_100_distance_sequence_verified=True)
    total_pages=0
    for tag in summary['cases']:
        d=json.loads((folder/(tag+'.json')).read_text())
        logged=defaultdict(list)
        with gzip.open(folder/d['ledger'],'rt') as stream:
            for r in csv.DictReader(stream,delimiter='\t'):
                p=int(r['page']);q=int(r['qid']);g=int(r['round']);tick=int(r['offered_ps'])
                assert r['sha256']==hashlib.sha256(raw[8*p:8*p+8,1:].tobytes()).hexdigest()
                assert d['results'][q]['begin_ps']<=tick<=d['results'][q]['end_ps']
                logged[q,g].append(p)
                total_pages+=1
        for r in d['results']:
            q=r['qid']
            assert r['hits']==len(set(r['answer'])&set(original[q,1:11].tolist()))
            groups=[logged[q,g] for g in range(r['groups'])]
            assert all(len(set(ps))==len(ps)>0 for ps in groups)
            assert sum(map(len,groups))==r['page_returns']
        assert d['rd']['total_senses']==d['rd']['demand_senses']+d['rd']['copy_senses']
        assert d['rd']['copy_senses']==d['ftl']['copy_senses']
    return dict(exhaustive_search_rows_per_query=len(raw),official_neighbors_checked=400,
                checks=ordered,ledger_pages_verified=total_pages)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('/home/kexin/DAC-2027-archive-20261211/data/sift'))
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    report=check(args.data,args.out)
    (args.out/'independent.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
