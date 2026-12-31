"""Cross-check every accepted GPU run against the final E040 trace manifest."""
import csv, json, sys
from run import A, E, ROOT, sha, rel

def collect(rid):
    d=E/'results'/rid
    m=json.loads((d/'run.json').read_text())
    assert m['run_id']==rid and m['status']=='completed' and m['exit_code']==0
    for name,h in m['raw_sha256'].items():
        assert sha(ROOT/name)==h,name
    return d,m

def main():
    if not __debug__:raise RuntimeError('enable assertions')
    gpu,m=collect('gpu-002')
    measurements=json.loads((A/'accounting-002.json').read_text())
    assert measurements['manifest']==sha(gpu/'run.json')
    pressure,p=collect('gpu-pressure-001')
    load=json.loads((pressure/'raw/summary.json').read_text())
    assert load['keys']==sha(pressure/'raw/group-keys.npy')
    assert load['peak_bytes']<=7*2**30
    audit=json.loads((E/'results/refresh-001/run.json').read_text())
    assert audit['status']=='completed' and audit['dataset']['gpu_manifest']==sha(gpu/'run.json')
    records=[]
    for i,mode in enumerate(['batch8','slice8','slice1','auto8'],1):
        run,raw=collect(f'gpu-trace-{i:03d}')
        info=json.loads((run/'raw/trace.json').read_text())
        assert info['origin']=='refresh-001'
        assert info['trigger_sha']==sha(gpu/'raw/triggers.csv')
        assert info['corrupt_byte_check']==[2048,2047,0,1]
        for rep,case in enumerate(info['cases']):
            assert case['case']==f'{mode}-r{rep}'
            assert case['published']==case['acks']==11559448 and case['doorbells']==45163
            assert case['copies_bytes']==80*2**20 and case['committed']==case['erased']==case['reclaimed']==10
            assert case['relocated_checked_bytes']==case['relocated']*4096
            assert case['errors']==case['refs_left']==0 and case['gpu_bytes']<=7*2**30
            assert len(case['inputs'])==9 and case['inputs'].items()<=audit['raw_sha256'].items()
            records.append({k:v for k,v in case.items() if k not in ('inputs','events')}|
                           {'run':run.name,'manifest':sha(run/'run.json')})
    assert len(records)==8
    print(json.dumps(dict(gpu_002=sha(gpu/'run.json'),pressure=sha(pressure/'run.json'),
        eventlab=sha(E/'results/refresh-001/run.json'),traces=records,peak_bytes=load['peak_bytes'],
        totals={k:sum(c[k] for c in records) for k in ['acks','copies_bytes','relocated','commit_refs']}),indent=2))

if __name__=='__main__':main()
