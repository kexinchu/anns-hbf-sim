"""Verify the open-loop clock decomposition, matched streams and ordered-ID digests."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def main(folder):
    result=json.loads((folder/'result.json').read_text())
    ref=json.loads((folder/'ordered-reference.json').read_text())
    source=folder/result['raw']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==result['raw_sha256']
    assert result['ordered_id_reference_sha256'] in {
        ref['original_sha256'],hashlib.sha256((folder/'ordered-reference.json').read_bytes()).hexdigest()}
    paired=defaultdict(dict)
    counted=0
    for line in gzip.open(source,'rt'):
        s=json.loads(line)
        rate,rep,policy=s['rate'],s['repeat'],s['policy']
        wanted=next(t for t in result['trials'] if (t['rate'],t['repeat'])==(rate,rep))
        assert policy not in paired[rate,rep]
        paired[rate,rep][policy]=s['scheduled_ns']
        n=32
        planned=np.array(s['scheduled_ns']).reshape(-1,n)
        assert len(planned)==36 and np.all(np.diff(planned.ravel())>0)
        metrics=defaultdict(list)
        prev=0
        hit_count=0
        for b,(deadlines,rec) in enumerate(zip(planned,s['records'],strict=True)):
            real=np.array(rec['actual_arrival_ns'])
            start,finish=rec['start_ns'],rec['finish_ns']
            assert np.all(real>=deadlines) and np.all(np.diff(real)>=0)
            assert prev<=start and real[-1]<=start<=finish
            if b>=4:
                match=ref['records'][b-4][policy]
                assert match['hits']==rec['hits'] and match['ordered_host_u32_ids_sha256']==rec['ordered_ids_sha256']
                hit_count+=rec['hits']
                backlog=max(prev-real[-1],0)
                dispatch=start-max(prev,real[-1])
                segments=dict(formation=real[-1]-real,queue=backlog,dispatch=dispatch,
                              service=finish-start,actual_response=finish-real,
                              planned_response=finish-deadlines,emitter_lag=real-deadlines)
                counted+=n
                for key,span in segments.items():
                    metrics[key].extend(np.broadcast_to(span,(n,)).tolist())
            prev=finish
        arm=wanted['arms'][policy]
        assert hit_count==arm['hits']
        for key,values in metrics.items():
            a=np.asarray(values)/1e6
            actual=[a.mean(),*np.quantile(a,[.5,.95,.99])]
            reported=[arm['request_ms'][key][s] for s in ('mean','p50','p95','p99')]
            np.testing.assert_allclose(actual,reported,rtol=1e-12,atol=1e-12)
    assert len(paired)==12 and counted==24*1024
    for arms in paired.values():
        assert arms['independent']==arms['single_sponsor']
    assert len(result['full_audits'])==64
    for row in result['full_audits']:
        assert row['actual']<=row['budget']
        assert row['ids_sha256']==ref['records'][row['batch']][row['policy']]['ordered_host_u32_ids_sha256']
    print(f'Verified twelve matched schedules, {counted} timed query responses, and all 64 test-batch policy plans.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
    main(p.parse_args().folder)
