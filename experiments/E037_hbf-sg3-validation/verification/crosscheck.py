"""Check the released tables against a separate reconstruction from raw receipts."""
from pathlib import Path
from collections import Counter
from math import isclose
from hashlib import sha256
import csv
import gzip
import json
import sys
from references import wire

BASE=Path(__file__).resolve().parent
E=BASE.parent
SIZES={'small':36,'coldpack':24,'contrast':4,'service':8,'media':9,'cube':8,'module':16,'sk':10,
       'split':4,'cold16':2,'cold32':2,'hot16':2,'hot32':2,'long':8,'threshold':4}

def near(x,y):
    assert isclose(float(x),y,rel_tol=1e-12,abs_tol=1e-10),(x,y)

def table(dirname,key):
    with (dirname/f'{key}.csv').open() as stream:
        return list(csv.DictReader(stream))

def check(summary,directory):
    report=json.loads(summary.read_text())
    index={}
    for tag,run in report['runs'].items():
        suite=run['suite']
        assert len(run['cases'])==SIZES[suite]
        for name,case in run['cases'].items():
            ref=suite+'/'+name
            assert ref not in index
            index[ref]=case
    cases=table(directory,'cases')
    assert len(index)==sum(SIZES.values())==len(cases)==len(set((x['suite'],x['name']) for x in cases))
    for x in cases:
        q=index[x['suite']+'/'+x['name']]
        for given,wanted in [('useful_bytes','bytes'),('peak_port','port'),('elapsed_ps','time_ps'),
                             ('cache_B','cache_bytes'),('peak_sensing','peak'),('max_link_ps','max_link_ps'),
                             ('first_response_issue_ps','first_wire_ps'),('core_wait_ps','core_wait_ps'),
                             ('full_events','full'),('requests','n'),('channels','channels'),('rate','rate')]:
            assert int(x[given])==q[wanted]
        near(x['wire_GBps'],q['GBps'])
        assert int(x['fill_plus_idle_ps'])==q['time_ps']-q['max_link_ps']
    pairs=table(directory,'pairs')
    assert len(pairs)==len({(r['small'],r['large']) for r in pairs})==28
    published={'sk/cold-192-1':3.0719,'sk/port16-192-1':.478,'sk/tsv32-192-1':1.006,
               'contrast/aligned-192-1':.524}
    assert {r['small'] for r in pairs if r['published_TBps']}==set(published)
    for row in pairs:
        a,b=index[row['small']],index[row['large']]
        assert a['rate']==b['rate'] and a['channels']==b['channels']==int(row['channels'])
        assert b['bytes']==2*a['bytes']
        ratio=(b['bytes']-a['bytes'])/(b['time_ps']-a['time_ps'])
        near(row['B1_T1_TBps'],a['bytes']/a['time_ps'])
        near(row['B2_T2_TBps'],b['bytes']/b['time_ps'])
        near(row['delta_TBps'],ratio)
        if a['channels']==1:near(row['x16_if_symmetric_TBps'],16*ratio)
        else:assert not row['x16_if_symmetric_TBps']
        if row['small'] in published:
            ref=published[row['small']]
            near(row['published_TBps'],ref)
            near(row['relative_pct'],(ratio-ref)*100/ref)
    media=table(directory,'media')
    assert len(media)==len({r['name'] for r in media})==9
    for r in media:
        x,y,delta=report['checks']['array_GBps_ours_paper_delta_pct'][r['name']]
        near(r['ours_array_GBps'],x)
        near(r['hbf_sim_array_GBps'],y)
        near(r['delta_pct'],delta)
    service=table(directory,'service')
    assert len(service)==len({r['name'] for r in service})==8
    ref={x['name']:x for x in table(E/'coordinator/public','external_summary')}
    for r in service:
        n=r['name']
        adj=index[f'service/{n}']['time_ps']/1e6
        near(r['ours_us'],adj)
        for f,col in [('hbf','difference_HBFSim_pct'),('mqsim','difference_MQSim_pct')]:
            published_us=float(ref[n][f+'_span_ns'])/1000
            near(r[col],(adj/published_us-1)*100)
    runs={r['suite']:k for k,r in report['runs'].items()}
    windows=table(directory,'windows')
    assert len(windows)==len({r['case'] for r in windows})==24
    for r in windows:
        n=int(r['module_MiB'])
        tag=r['case']
        x=index[r['suite']+'/'+tag]
        single=index[('module/' if n<=32 else 'long/')+tag]
        assert single['time_ps']==x['time_ps'] and single['bytes']==n*2**20
        assert x['window_idle_ps']==int(r['gap_ps'])==0
        assert x['first_wire_ps']+3000==int(r['fill_ps'])
        near(r['single_module_GBps'],single['GBps'])
        near(r['actual_window_TBps'],x['GBps']/1000)
        if n>32: near(r['x16_if_symmetric_TBps'],16*single['GBps']/1000)
        else:assert not r['x16_if_symmetric_TBps']
        for limit in [3000,3008,3072]:
            near(r[f'signed_vs_{limit}_GBps'],16*single['GBps']-limit)
    for suite,file in [('small','packing'),('coldpack','packing-cold')]:
        packed=table(E/'analysis',file)
        assert len(packed)==24
        by_key={(r['mode'],int(r['requests']),int(r['bytes_per_request'])):r for r in packed}
        for ref in wire():
            mode,n,w=[ref[x] for x in ('mode','pages','width')]
            k=f'{suite}/{mode}-{n}-{w//64}'
            x=index[k]
            r=by_key[mode,n,w]
            assert int(r['response_min_flits'])==ref['r_flits_min']
            assert int(r['request_min_flits'])==ref['ar_flits_min']
            assert int(r['commands'])==ref['commands']
            assert int(r['observed_window_ps'])==x['time_ps']
            assert int(r['payload_B'])==x['bytes']==n*w
            assert int(r['link_busy_ps'])==x['max_link_ps']
            near(r['ideal_response_packing_fraction'],n*w/(256*ref['r_flits_min']))
    tests=json.loads((E/'analysis/tests/differential.json').read_text())
    for case in tests:
        src=E/'results'/runs[case['suite']]/'raw'/(case['name']+'.jsonl.gz')
        assert sha256(gzip.decompress(src.read_bytes())).hexdigest()==case['sha256']
        assert case['modes']==['ON','CHECK','OFF']
    return {'suites':len(runs),'cases':len(index),'full_event_cases':sum(t['full'] for t in index.values()),
            'summary_cases':sum(not t['full'] for t in index.values()),'pairs':len(pairs),
            'service':len(service),'media':len(media),'matched_differential_outputs':len(tests),
            'windows':len(windows),'packing_hot_and_cold':len(packed)*2}

if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
