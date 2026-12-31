"""Reconstruct the independent-plane component of arXiv:2612.04793v2 Fig. 5a."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
from xml.etree import ElementTree

import numpy as np

PAGE = 4096
PLANES = 16*8
READ_GBS = 80
READ_US = 2.0
PROGRAM_US = 100.0
OTHER_US = 2.1814 - READ_US  # paper's isolated full request, without contention
RATES = (0.0, .25, .5, 1.)
SEEDS = (131, 167, 223, 251, 307, 359, 401, 461)
WARM_US, END_US = 2000, 22000


def fifo(arrivals, duration):
    # Lindley recurrence in prefix-maximum form, including a possible empty period.
    previous_service = np.cumsum(duration)-duration
    return np.maximum.accumulate(arrivals-previous_service) + previous_service


def selftest():
    rng = np.random.default_rng(4461)
    ts = np.sort(rng.uniform(0, 300, 1000))
    duration = rng.choice([.05,.2,7], size=len(ts))
    expected = []
    available = 0
    for t,s in zip(ts, duration):
        current = max(t,available)
        expected.append(current)
        available = current+s
    assert np.allclose(fifo(ts,duration), expected,rtol=0,atol=1e-9)


def read_arrivals(seed):
    rng = np.random.default_rng(seed)
    # Independent uniform thinning of a Poisson process splits it into
    # independent plane processes at lambda/P. Conditional on N, the times
    # are the sorted uniform order statistics on this window.
    per_plane = READ_GBS*1e3/PAGE/PLANES
    return [np.sort(rng.uniform(0,END_US,rng.poisson(END_US*per_plane))) for _ in range(PLANES)]


def trial(reads, rate, separate=False):
    latencies, direct = [], 0
    nw = 0
    for plane, arrivals in enumerate(reads):
        measured = arrivals >= WARM_US
        if rate:
            dlu_gap = PAGE/(rate*1e3)
            written = np.arange((plane+.5)*dlu_gap, END_US, dlu_gap*PLANES)
        else:
            written = np.empty(0)
        nw += np.count_nonzero(written>=WARM_US)
        if separate:
            # Same write schedule goes to disjoint planes.
            written = np.empty(0)
        # No equal timestamps, since reads have continuous random arrivals.
        ts = np.concatenate((arrivals,written))
        ordering = np.argsort(ts,kind='stable')
        is_read = ordering < len(arrivals)
        service = np.where(is_read,READ_US,PROGRAM_US)
        starts = fifo(ts[ordering],service)
        read_end = starts[is_read]+READ_US+OTHER_US
        latencies.append((read_end-arrivals)[measured])
        program_start = starts[~is_read]
        if program_start.size:
            prior = np.searchsorted(program_start,arrivals[measured],side='right')-1
            valid = prior>=0
            direct += np.count_nonzero(arrivals[measured][valid] < program_start[prior[valid]]+PROGRAM_US)
    latency = np.concatenate(latencies)
    p50,p99,p999 = np.quantile(latency,[.5,.99,.999])
    return dict(p50_us=float(p50),p99_us=float(p99),p999_us=float(p999),reads=len(latency),
                writes=int(nw),arrived_during_program_fraction=direct/len(latency))


def extract(source):
    # Refer to the author's deposited TeX input, rather than a raster copy of a rendered page.
    with tarfile.open(source) as bundle:
        members = sorted(bundle.getnames())
        figure = bundle.extractfile('figures/mixed_row.pdf').read()
    figure_sha = hashlib.sha256(figure).hexdigest()
    if figure_sha != 'a706ef32b19ddb17088f60146182bc9317f61d4cf1e6ce30ff09a6b6ebcdf1c3': raise ValueError('unexpected figure revision')
    with tempfile.TemporaryDirectory() as td:
        pdf,svg = [Path(td)/name for name in ('mixed.pdf','mixed.svg')]
        pdf.write_bytes(figure)
        subprocess.run(['pdftocairo','-svg',pdf,svg],check=True)
        paths=ElementTree.parse(svg).findall('.//{*}path')
    lines=[]
    for p in paths:
        points=[(float(a),float(b)) for a,b in re.findall(r'[ML] (-?[\d.]+) (-?[\d.]+)',p.get('d',''))]
        if not points or not (15 < min(x for x,y in points) and max(x for x,y in points)<77): continue
        if p.get('stroke') and '97.406465)' in p.get('transform',''):
            lines.append((p.get('stroke'),points,'stroke-dasharray' in p.attrib))
    grid = [pts for col,pts,dashed in lines if dashed and col.startswith('rgb(79.998779%') and len(pts)==2]
    x_ticks = sorted(a[0] for a,b in grid if a[0]==b[0])
    y_ticks = sorted(a[1] for a,b in grid if a[1]==b[1])
    assert len(x_ticks)==5 and len(y_ticks)==5
    colors={'rgb(29.803467%':'p50_us','rgb(89.4104%':'p99_us','rgb(32.940674%':'p999_us'}
    data={}
    for col,pts,_ in lines:
        if len(pts)!=7:continue
        label=next(k for c,k in colors.items() if col.startswith(c))
        for x,y in pts:
            write=round(4*(x-x_ticks[0])/(x_ticks[-1]-x_ticks[0]),2)
            data.setdefault(write,{})[label]=10**(4*(y-y_ticks[0])/(y_ticks[-1]-y_ticks[0]))
    assert len(data)==7 and all(len(v)==3 for v in data.values())
    return data,figure_sha,members


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True,help='arXiv:2612.04793v2 source tarball')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    selftest()
    paper,fig_sha,members=extract(args.source)
    all_trials = {rate:[] for rate in RATES}
    for seed in SEEDS:
        reads=read_arrivals(seed)
        for rate in RATES:
            all_trials[rate].append(trial(reads,rate))
        disjoint=trial(reads,.25,True)
        assert disjoint['writes']==all_trials[.25][-1]['writes']
        assert all(disjoint[k]==all_trials[0][-1][k] for k in ('p50_us','p99_us','p999_us','reads'))
    metrics=('p50_us','p99_us','p999_us','arrived_during_program_fraction')
    summaries={}
    for rate,rows in all_trials.items():
        summaries[rate]={k:dict(mean=float(np.mean([r[k] for r in rows])),
                                  min=float(min(r[k] for r in rows)),max=float(max(r[k] for r in rows)))
                         for k in metrics}
    result=dict(source_url='https://arxiv.org/src/2612.04793v2',source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                paper_figure_sha256=fig_sha,source_members=members,paper_fig5a=paper,
                implementation='Independent FIFO plane service plus the paper L0 minus tR. No inference of host/TSV queueing.',
                numpy=np.__version__,input=dict(planes=PLANES,read_GBps=READ_GBS,read_us=READ_US,
                    program_us=PROGRAM_US,additional_isolated_us=OTHER_US,warmup_us=WARM_US,end_us=END_US,
                    seeds=SEEDS,write_GBps=RATES,bytes=PAGE),per_seed=all_trials,summary=summaries,
                paired_p99_inflations=[b['p99_us']/a['p99_us'] for a,b in zip(all_trials[0],all_trials[.25])],
                disjoint_025_write_p99_identical_to_read_only_all_seeds=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
