"""Read archived E033 traces. Default: verify. --write: export batch pairs and a plot."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E = ROOT / 'experiments/E033_spann-refresh'


def read(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def load(run, table, us, x):
    folder = E / 'results' / run
    path = folder / 'raw' / (table + '.csv')
    info = json.loads((folder / 'run.json').read_text())
    assert info['status'] == 'completed'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['raw_sha256'][str(path.relative_to(ROOT))]
    return [r for r in read(path) if tuple(int(r[k]) for k in ('us','X','rate','die_groups')) == (us,x,0,64)]


def summarize(run, us, x):
    cases, batches, events = [load(run, name, us, x) for name in ('cases','batches','events')]
    windows = {r['seed']:float(r['wall_ms']) for r in cases}
    total = sum(windows.values())
    assert len(windows) == len(cases)
    assert len(events) == sum(int(r['refreshes']) for r in cases)
    assert len(batches) == len(cases)*32
    occupied = sum(max(0, min(windows[r['seed']],int(r['end_tick'])/3e9)-int(r['start_tick'])/3e9)
                   for r in events)
    times = sorted([float(r['service_ms']) for r in batches for _ in range(64)])
    pos = .99*(len(times)-1)
    p99 = times[int(pos)] + (pos-int(pos))*(times[math.ceil(pos)]-times[int(pos)])
    vals = dict(qps=len(times)*1000/total, die_write_pct=100*occupied/(total*64),
                mean_ms=statistics.mean(times), p99_ms=p99, cycle_us=1000*total/len(batches),
                exposed_us=statistics.mean(float(r['wait_us']) for r in batches),
                hbm_us=statistics.mean(float(r['hbm_us']) for r in batches))
    table = 'threshold' if x == 100_000 else 'closed'
    row, = [r for r in read(E/'analysis'/(table+'.csv')) if int(r['us'])==us and int(r['X'])==x]
    assert all(abs(float(row[k])-v)<1e-6 for k,v in vals.items())
    print(f"{x:7d} reads  {us:5d} us  {vals['qps']:9.2f} QPS  "
          f"mean {vals['mean_ms']:.3f} ms  p99 {p99:.3f} ms  wait {vals['exposed_us']:.2f} us")
    return vals,batches,events


def pairs(off, on, events):
    baseline = {r['batch']: r for r in off}
    assert len(baseline)==len(off)==32
    key = lambda r:(int(r['seed']),int(r['batch']))
    fired = Counter(map(key, events))
    assert set(map(key,on))=={(seed,i) for seed in range(3301,3309) for i in range(32)}
    assert len(on)==256 and sum(fired.values())==237 and len(fired)==161
    data = []
    for r in sorted(on,key=key):
        b = baseline[r['batch']]
        assert all(b[k]==r[k] for k in ('source_batch','rep','pages','refs'))
        for sample in [r,b]:
            assert abs(float(sample['finish_ms'])-float(sample['admit_ms'])-float(sample['service_ms']))<1.e-8
        before, after = map(float,[b['service_ms'],r['service_ms']])
        data.append(dict(seed=r['seed'],batch=r['batch'],rep=r['rep'],source_batch=r['source_batch'],
                         triggers=fired[key(r)],off_ms=before,on_ms=after,delta_ms=after-before))
    return data


def plot(values, groups):
    sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ink, teal, orange, grey = '#172F46','#007E71','#BE4E1D','#617B90'
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'text.color':ink,
                         'axes.edgecolor':'#B3C3D0','xtick.color':ink,'ytick.color':ink})
    fig,(a,b)=plt.subplots(1,2,figsize=(8.1,3.13))
    fig.subplots_adjust(left=.074,right=.974,bottom=.203,top=.715,wspace=.32)
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=4,labelsize=8)
    a.grid(axis='x',color='#E3E9EF',lw=.7)
    a.set_title('(a)  Time per batch by blocking interval',loc='left',fontweight='bold',fontsize=10,pad=37)
    a.set_xlim(0,4.55)
    a.set_xticks(range(5))
    a.set_xlabel('Elapsed time / batches completed (ms)',labelpad=6)
    a.set_yticks(range(4),['Off','1 ms','2 ms','4 ms'])
    a.set_ylim(3.58,-.58)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y',pad=6)
    for j,us in enumerate([0,1000,2000,4000]):
        v=values[us]
        cycle=v['cycle_us']/1000
        wait=v['exposed_us']/1000
        a.barh(j,cycle-wait,height=.59,color='#345975',label='Other time' if j==0 else None)
        a.barh(j,wait,height=.59,left=cycle-wait,color=orange,label='GPU waiting for pages' if j==0 else None)
        a.text(cycle+.07,j,f'{cycle:.2f}',va='center',fontsize=8)
    a.legend(ncol=2,frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(-.015,1.026),
             handlelength=1.35,columnspacing=1.35,handletextpad=.5,borderaxespad=0)
    b.grid(axis='y',color='#E3E9EF',lw=.7)
    b.set_title('(b)  Batch delays with 2 ms blocking',loc='left',fontweight='bold',fontsize=10,pad=37)
    b.set_ylim(0,1.04)
    b.set_xlim(-.4,5.4)
    b.set_xticks(range(6))
    b.set_yticks([0,.25,.5,.75,1])
    b.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    b.set_xlabel('Added latency vs. refresh off (ms)',labelpad=6)
    b.axvline(1,color=grey,ls=':',lw=1.1)
    for ds,col,lab,ls in [(groups[1],orange,'Triggered (161)','-'),(groups[0],teal,'No trigger (95)','--')]:
        xx=[-.4]+sorted(set(ds))+[5.4]
        assert min(ds)>xx[0] and max(ds)<xx[-1]
        yy=[sum(v>x for v in ds)/len(ds) for x in xx]
        b.step(xx,yy,where='post',color=col,ls=ls,lw=1.65,label=lab)
    b.set_ylabel('Fraction of batches above x',fontsize=8,labelpad=3)
    b.legend(ncol=2,frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(-.015,1.026),
             handlelength=1.6,columnspacing=1.35,handletextpad=.5,borderaxespad=0)
    b.plot([1],[45/95],'o',color=teal,ms=4)
    b.annotate('45 of 95',xy=(1,45/95),xytext=(-.17,.22),color=teal,fontsize=8.3,
               arrowprops=dict(arrowstyle='-',color=teal,lw=.9))
    fig.text(.074,.943,'SPANN  ·  LAION-30M  ·  Simulation  ·  64 queries per batch  ·  Up to 2 batches in flight  ·  10⁶ reads per block',
             color=grey,fontsize=8.4)
    fig.savefig(HERE/'refresh.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(HERE/'refresh.png',dpi=210)
    plt.close(fig)


def main(write):
    coverage=read(E/'analysis/coverage.csv')
    assert len(coverage)==64 and all(int(r['domains'])==64 for r in coverage)
    print('Mean physical page senses per batch',sum(int(r['pages']) for r in coverage)/32)
    vals={}
    vals[0],off,_=summarize('check-001',0,0)
    for us in (1000,2000,4000,52600):
        vals[us],on,ev=summarize('refine-001' if us in (2000,4000) else 'sweep-002',us,1_000_000)
        if us==2000:
            data=pairs(off,on,ev)
        def change(k):return vals[us][k]-vals[0][k]
        assert abs(change('cycle_us')-change('exposed_us')-change('hbm_us'))<1.e-5
    for us in (1000,52600):
        summarize('sweep-002',us,100_000)
    groups=[[r['delta_ms'] for r in data if int(bool(r['triggers']))==flag] for flag in (0,1)]
    for g in groups:
        print('N, >1 ms, min, max',len(g),sum(x>1 for x in g),min(g),max(g))
    assert (len(groups[0]),sum(v>1 for v in groups[0]))==(95,45)
    if write:
        with (HERE/'paired.csv').open('w',newline='') as fh:
            writer=csv.DictWriter(fh,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        plot(vals,groups)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Regenerate derived CSV, PDF and PNG')
    main(parser.parse_args().write)
