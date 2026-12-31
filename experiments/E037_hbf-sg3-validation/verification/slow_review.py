"""Audit the coordinator's one-factor tR counterexample using its unmodified raw logs."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

ROOT=Path(__file__).resolve().parents[1]
ORIG=ROOT/'results/cube-001'
OTHER=ROOT/'results/slow-001'
def digest(data):return sha256(data).hexdigest()

def inspect():
    runs=[json.loads((d/'run.json').read_bytes()) for d in [ORIG,OTHER]]
    assert all(x['status']=='completed' and x['exit_code']==0 for x in runs)
    assert {x['source_versions']['binary'] for x in runs}=={digest((ORIG/'raw/hbf_detailed_read').read_bytes())}
    base={x['name']:x for x in map(json.loads,(ORIG/'raw/cases.jsonl').read_bytes().splitlines())}
    alt=json.loads((OTHER/'raw/cases.json').read_bytes())
    assert len(alt)==6
    results={}
    for us in (2,3,4,20):
        times=[]
        for size in (1,2):
            k=f'cold-192-{size}'
            cmd=base[k]
            data=gzip.decompress((ORIG/'raw'/(k+'.tsv.gz')).read_bytes())
            assert digest(data)==cmd['input_sha256']
            assert len(set(data.splitlines()))==4096*size
            before=gzip.decompress((ORIG/'raw'/(k+'.jsonl.gz')).read_bytes())
            assert digest(before)==cmd['output_sha256']
            current=before
            if us!=2:
                name=f'tr{us}-{size}'
                x=alt[name]
                assert x['returncode']==0 and x['input_sha256']==cmd['input_sha256']
                args=cmd['argv'].copy()
                args[args.index('--tr-ps')+1]=str(us*10**6)
                assert x['argv']==args
                current=(OTHER/'raw'/(name+'.jsonl')).read_bytes()
                assert digest(current)==x['sha256']
            cfg,r=map(json.loads,current.splitlines())
            assert cfg==dict(json.loads(before.splitlines()[0]),tr_ps=us*10**6)
            n=4096*size
            assert r['senses']==r['requests']==r['commands']==r['decodes']==n
            assert r['drained'] and r['cache_hits']==0 and r['useful_bytes']==n*4096==64*r['beats']
            assert r['peak_port']==128 and r['peak_sensing']==2048 and r['core_busy_ps']==32000*n
            assert r['first_sense_ps']==23063 and r['first_response_issue_ps']==us*10**6+157063
            assert r['max_link_ps']==n//16*21334 and r['link_busy_ps']==n*21334
            t=r['elapsed_ps']
            assert t==r['last_response_ps'] and t>=n//2048*(us*10**6+34000)
            assert t>=r['max_link_ps']+us*10**6+160063
            times.append(t)
        full=[(i+1)*2**24/t for i,t in enumerate(times)]
        slope=2**24/(times[1]-times[0])
        ceiling=2048*4096/(us*10**6)
        if us>2: assert max(full)<ceiling<3
        results[us]=dict(full_TBps=full,slope_TBps=slope,sense_only_limit_TBps=ceiling,
                         id_limit_at_L0_TBps=2048*4096/(us*10**6+181397))
    return results

if __name__=='__main__':print(json.dumps(inspect(),indent=2))
