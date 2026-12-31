"""Validate the new full-cube 188 GB/s windows from immutable receipts only."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

EXP=Path(__file__).resolve().parents[1]
REF=EXP/'results/cold32-001'
def sha(data):
    return hashlib.sha256(data).hexdigest()

def inspect(run):
    path=EXP/'results'/run
    baseline,meta=[json.loads((k/'run.json').read_bytes()) for k in [REF,path]]
    assert all(m['status']=='completed' and m['exit_code']==0 for m in (baseline,meta))
    assert sha((REF/'raw/hbf_detailed_read').read_bytes())==baseline['source_versions']['binary']==meta['source_versions']['binary']
    raw=path/'raw'
    orig=next(r for r in map(json.loads,(REF/'raw/cases.jsonl').read_bytes().splitlines()) if r['name']=='cold-188-32')
    orig_cfg=json.loads(gzip.decompress((REF/'raw/cold-188-32.jsonl.gz').read_bytes()).splitlines()[0])
    measurements={}
    cases=[json.loads(r) for r in (raw/'cases.jsonl').read_bytes().splitlines()]
    first=EXP/'results/full188-001'
    assert json.loads((first/'run.json').read_bytes())['status']=='failed'
    rejected=[json.loads(s) for s in (first/'raw/cases.jsonl').read_bytes().splitlines()]
    for a,b in zip(rejected,cases,strict=True):
        assert a['returncode']==1 and 'prlimit:' in a['stderr'] and a['output_sha256']==sha(b'')
        assert all(a[key]==b[key] for key in ('name','argv','n','path','input_sha256','beats'))
        assert sha(gzip.decompress((first/'raw'/(a['name']+'.tsv.gz')).read_bytes()))==a['input_sha256']
    for r,mib in zip(cases,[128,160],strict=True):
        name=f'cold-188-{mib}'
        assert r['name']==name and r['argv']==orig['argv'] and r['returncode']==0
        N=4096*mib
        assert (r['n'],r['beats'],r['path'])==(N,64,'cold')
        d=hashlib.sha256()
        occupancy=Counter()
        pre=hashlib.sha256()
        with gzip.open(raw/f'{name}.tsv.gz','rb') as stream:
            for expected,row in zip(range(N),stream,strict=True):
                d.update(row)
                if expected<orig['n']:pre.update(row)
                page,first,count=map(int,row.split())
                x,ch=divmod(page,16)
                g,local=divmod(x,128)
                die,lane=divmod(local,32)
                plane,b=divmod(lane,4)
                logical=(128*g+16*plane+4*b+die)*16+ch
                assert expected==logical and (first,count)==(0,64)
                occupancy[ch,die,b,plane]+=1
        assert pre.hexdigest()==orig['input_sha256'] and d.hexdigest()==r['input_sha256']
        assert len(occupancy)==2048 and set(occupancy.values())=={N//2048}
        out=gzip.decompress((raw/f'{name}.jsonl.gz').read_bytes())
        assert sha(out)==r['output_sha256']
        cfg,t=map(json.loads,out.splitlines())
        assert cfg==dict(orig_cfg,initialized_pages=N)
        assert cfg['capacity_bytes']==512*2**30 and cfg['channels']==16 and cfg['warmed_pages']==0
        assert cfg['link_rate']==188 and cfg['sk_stages']==1 and cfg['tr_ps']==2000000
        assert t['drained'] and t['requests']==t['senses']==t['commands']==t['decodes']==N
        assert t['cache_hits']==0 and t['core_busy_ps']==32000*N
        assert t['peak_qd']==t['peak_sensing']==2048 and t['peak_port']==128
        assert t['beats']==64*N and t['useful_bytes']==4096*N
        assert t['link_busy_ps']==N*21788==16*t['max_link_ps']
        assert t['first_sense_ps']==23063 and t['first_response_issue_ps']==2157063
        T=t['elapsed_ps']
        assert T==t['last_response_ps'] and T>=t['max_link_ps']+2160063
        assert T>=2034000*max(occupancy.values())
        measurements[mib]=dict(channels=16,pages=N,page_reads_per_slot=N//2048,elapsed_ps=T,
            host_B_per_ps=4096*N/T,return_idle_ps=T-2160063-t['max_link_ps'],at_least_3=(4096*N>=3*T))
    small,large=measurements.values()
    slope=(large['pages']-small['pages'])*4096/(large['elapsed_ps']-small['elapsed_ps'])
    return dict(full=measurements,delta_TBps=slope)

if __name__=='__main__':print(json.dumps(inspect(sys.argv[1]),indent=2))
