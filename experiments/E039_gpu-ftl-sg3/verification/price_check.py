"""Rebuild E039 price rows using exact rational arithmetic on raw decimal inputs."""
import argparse
import csv
import json
from fractions import Fraction as F
from statistics import median
from pathlib import Path

from ledger import H, ROOT, E38, T, check_run, digest, rows

R=F('14.56128')/67
OLD=Path(json.loads((E38.parent/'input/contract.json').read_text())['source_tree'])


def records(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def ticks(ms):
    n=ms*T+F(1,2)
    return n.numerator//n.denominator


def main(run):
    check_run(run)
    raw=run/'raw'
    src=json.loads((raw/'inputs.json').read_text())
    for f,h in src['local'].items():
        assert digest(ROOT/f)==h
    for f,h in src['archive'].items():
        tree,name=f.split('/',1)
        assert digest((OLD if tree=='2b70' else ROOT)/name)==h
    assert src['method']==digest(raw/'source/experiments/E039_gpu-ftl-sg3/configs/pricing.md')
    assert src['audit']==digest(ROOT/'docs/research/hbf-gpu-ftl-audit-20261224/audit.py')
    old=rows(E38/'input-001/raw/fees.csv')
    route=records(OLD/'experiments/E036_locality-service/results/host-routegemm-002/raw/cost.csv')
    ctl=records(ROOT/'experiments/E021_software-feed/results/confirm-001/raw/calibration.csv')
    fixed={int(r['j']):F(r['unscaled_ms']) for r in ctl if r['mode']=='span'}
    gpu='stable-001' if 'stable' in run.name else 'device-001'
    for name in ('trials.csv','cost.csv'):
        assert str((H.parent/'gpu'/gpu/name).relative_to(ROOT)) in src['local']
    trials=records(H.parent/'gpu'/gpu/'trials.csv')
    samples=records(H.parent/'gpu'/gpu/'cost.csv')
    returns=records(H.parent/'results/score-003/raw/return.csv')
    results=[]
    for mode in ('resident','residual'):
        bills=rows(raw/mode/'fees.csv')
        assert len(bills)==64
        for rep in (0,1):
            slice_cost={key:0 for key in ('front_ticks','publish_ticks','post_ticks','pre_ticks')}
            fees=[r for r in trials if r['mode']=='resident' and int(r['rep'])==rep and int(r['trial'])>=0]
            assert len(fees)==3 and all(int(r['scalar_waits'])==int(r['scalar_d2h_bytes'])==0 for r in fees)
            sub=median(max(F(0),F(r['wall_ns'])/1000000-F(r['cuda_ms'])) for r in fees)/16
            for k in range(16):
                gemm=[r for r in route if r['split']==f'p{rep}' and int(r['b'])==k]
                route_ms=median(F(r['ms']) for r in gemm)*R+median(max(F(0),F(r['wall_ms'])-F(r['ms'])) for r in gemm)
                setup=F(1,100)+(sub if mode=='resident' else fixed[rep*16+k])
                result=[r for r in returns if (int(r['rep']),int(r['batch']))==(rep,k)]
                assert len(result)==3 and all(int(r['bytes'])==5120 for r in result)
                ret=median(F(r['wall_ms']) for r in result)
                for j in (0,1):
                    idx=32*rep+2*k+j
                    base=old[idx]
                    samples0=[r for r in samples if r['mode']=='resident' and int(r['trial'])>=0 and
                              (int(r['rep']),int(r['batch']),int(r['group']))==(rep,k,j)]
                    assert len(samples0)==3
                    def target(col):
                        return R*median(int(r[col]) for r in samples0)/1000000
                    expected=dict(base,front_ticks=0 if j else ticks(setup+route_ms+target('front_ns')),
                        pre_ticks=ticks(target('drain_ns')+target('slot_ns')),
                        post_ticks=base['post_ticks'] if mode=='residual' else ticks(ret)*j,
                        publish_ticks=ticks(target('publish_ns')))
                    assert bills[idx]==expected,(mode,idx,expected,bills[idx])
                    for name in slice_cost:
                        slice_cost[name]+=expected[name]
            results.append(dict(mode=mode,rep=rep,raw_graph_residual_us_B64=float(sub*1000),
                charged_us_B64={k.removesuffix('_ticks'):v*1000/T/16 for k,v in slice_cost.items()},
                fees_sha256=digest(raw/mode/'fees.csv')))
    print(json.dumps(dict(run=run.name,manifest_sha256=digest(run/'run.json'),checked_rows=128,passes=results),indent=2))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    main(ap.parse_args().run.resolve())
