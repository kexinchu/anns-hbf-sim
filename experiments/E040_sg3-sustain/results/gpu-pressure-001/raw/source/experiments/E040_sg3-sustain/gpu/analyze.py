"""Reproduce clocks and cost deltas from immutable T145 raw measurements."""
import csv, json, statistics, sys
from run import E, A, ROOT, sha, rel

def main(rid):
    run=E/'results'/rid
    meta=json.loads((run/'run.json').read_text())
    assert meta['status']=='completed' and not meta['environment']['processes']
    for k,d in meta['raw_sha256'].items():assert sha(ROOT/k)==d
    raw=run/'raw'
    stats=json.loads((raw/'stats.json').read_text())
    assert stats['fault_test'][1:]==[0,1] and stats['peak_bytes']<=7*2**30
    def table(name):
        with (raw/name).open() as f:
            for d in csv.DictReader(f):
                yield {k:(float(v) if k=='elapsed_ns' else int(v)) for k,v in d.items()}
    def idx(r):
        return tuple(r[k] for k in ('rep','host','dynamic','payload','trial'))
    trials={idx(r):r for r in table('trials.csv')}
    marks={(*idx(r),r['epoch']):r for r in table('timing.csv')}
    assert len(trials)==60 and len(marks)==60*32
    n=11559448
    for k,r in trials.items():
        group=[marks[(*k,i)] for i in range(1,33)]
        for phase in ('sq','cq'):
            for g in group:assert g[phase+'_end_ns']-g[phase+'_begin_ns']==g[phase+'_ns']
            assert r[phase+'_ns']==sum(g[phase+'_ns'] for g in group)
            assert sum(g[phase+'_pages'] for g in group)==n
        assert r['triggered']==10*r['dynamic'] and not r['refs_left'] and not r['errors']
        assert r['sq_ns']+r['cq_ns'] < r['elapsed_ns']
    trigger=list(table('triggers.csv'))
    assert len(trigger)==20
    for r in trigger:assert r['target']==2040*256+(r['key']&255)
    out={'run':rid,'manifest':sha(run/'run.json'),'peak_bytes':stats['peak_bytes'],'control_bytes':stats['control_bytes'],
         'workload_pages':n,'target_Mpps':n*38000/1024/1e6,'sq_bytes':n*16,'cq_bytes':n*16,'bells_bytes':45163*8,
         'payload_bytes':n*4096,'modes':[],'costs':[]}
    for rep in (0,1):
        for host,dynamic,payload in [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0,1,1)]:
            vals=[trials[rep,host,dynamic,payload,t] for t in range(5)]
            record=dict(rep=rep,host=host,dynamic=dynamic,payload=payload)
            for name in ('elapsed','sq','cq','wall'):
                ns=[row[name+'_ns'] for row in vals]
                record[name+'_ns']=statistics.median(ns)
                record[name+'_Mpps']=n*1000/statistics.median(ns)
                record[name+'_Mpps_range']=[n*1000/max(ns),n*1000/min(ns)]
            if payload:record['payload_GBs']=n*4096/record['elapsed_ns']
            out['modes'].append(record)
        fees=[r for r in table('cost.csv') if r['rep']==rep]
        assert len(fees)==32
        for i,r in enumerate(fees,1):
            assert r['epoch']==i
            for key,col in [('publish','sq_ns'),('cq','cq_ns')]:
                diffs=[marks[rep,0,1,0,t,i][col]-marks[rep,0,0,0,t,i][col] for t in range(5)]
                assert r[key+'_signed_ns']==statistics.median(diffs)
                assert r[key+'_extra_ns']==max(0,statistics.median(diffs))
        out['costs'].append(dict(rep=rep,**{k:sum(r[k] for r in fees) for k in fees[0] if k.endswith('_ns')}))
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main(sys.argv[1])
