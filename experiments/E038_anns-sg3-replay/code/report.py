"""Recheck a complete matrix from its original ledgers, or a portable receipt archive."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
sys.path.insert(0, str(E/'input'))
from check_schedule import check, require

N = 11559448
T = 3000000000
TARGET = 38000
Q = 1024
CASES = [(f'{mode}-{tr}-r{rep}',mode,tr,rep) for mode in ('plane','bank')
         for tr in (2,3,4) for rep in (0,1)]
FILES = ['run.json'] + [f'raw/{case}/{name}' for case,*_ in CASES
                        for name in ('groups.csv','stats.json','receipt.json')]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def analyse(folder):
    meta = json.loads((folder/'run.json').read_bytes())
    require(meta['status']=='completed' and meta['experiment_id']=='E038' and meta['exit_code']==0, 'run')
    require(meta['dataset']['manifest_sha256']==json.loads((E/'input/input-001.json').read_text())['files']['run.json'],
            'input manifest does not match the archived original')
    run_id = meta['run_id']
    require(bool(re.fullmatch('[a-z0-9-]+',run_id)), 'bad run ID')
    for f in FILES[1:]:
        key = (E/'results'/run_id/f).relative_to(ROOT).as_posix()
        require(sha((folder/f).read_bytes())==meta['raw_sha256'][key], f)
    results = []
    for case,mode,tr,rep in CASES:
        here = folder/'raw'/case
        receipt = json.loads((here/'receipt.json').read_bytes())
        require(receipt['returncode']==0 and receipt['command'][2:5]==[str(rep),str(tr),str(int(mode=='bank'))],case)
        s = json.loads((here/'stats.json').read_bytes())
        require((s['tr_us'],s['strict'],s['prefix'])==(tr,int(mode=='bank'),0),case)
        r = check(rep,here/'groups.csv')
        require(r['stats_checked'] and r['pages']==N and s['drained'],case)
        require(s['peak_arb']<=(256 if mode=='bank' else 2048) and s['peak_port']<=128 and
                s['peak_accepted']<=128 and s['peak_ingress']<=16 and s['peak_egress']<=8,case)
        require(s['core_busy_ps']==s['senses']*32000 and s['link_busy_ps']==N*21334 and
                s['max_link_ps']*3<=s['wall_ticks'],case)
        item = dict(mode=mode,tr_us=tr,rep=rep,**{k:r[k] for k in
                    ('wall_ticks','wall_ms','qps','mean_ms','p99_ms','useful_GBs','returned_GBs')})
        item.update(delta_to_limit_us=(r['wall_ms']-Q*1000/TARGET)*1000,
                    meets_38k=Q*1000*T>=TARGET*r['wall_ticks'],meets_mean=r['mean_ms']<=10)
        item.update({k+'_ms':v/T for k,v in r['ticks'].items()})
        item.update({k:s[k] for k in ('delivered','senses','cache_hits','peak_slots','peak_qd','peak_sink',
                    'peak_arb','peak_port','peak_ingress','peak_egress','peak_accepted','events')})
        item.update({k+'_us_per_page':s[k+'_ps']/N/1e6 for k in
                    ('host_wait','bank_wait','core_wait','egress_wait','response_wait')})
        results.append(item)
    return results


def graph(rows):
    # Exact values appear in the CSV. Pooled throughput weights by elapsed time.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 484" width="880" height="484">',
           '<title>LAION 30M, pooled query throughput at three sensing times</title>',
           '<rect width="880" height="484" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#14273a">']
    def label(x,y,value,size=15,extra=''):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{value}</text>')
    label(26,34,'LAION 30M   /   ANNS throughput on one SG3 stack',23,'font-weight="bold"')
    label(26,61,'Pooled QPS across two 1,024-query passes   ·   Fixed GPU timing and page order',16)
    def y(v):
        return 396-v*0.0071
    for value in range(0,40001,10000):
        svg.append(f'<path d="M 102 {y(value)} H 824" stroke="#dae2e8"/>')
        label(86,y(value)+5,f'{value:,}',14,'text-anchor="end"')
    for i,(mode,color) in enumerate([('plane','#10695e'),('bank','#984419')]):
        values = [2*Q*1000*T/sum(r['wall_ticks'] for r in rows if r['mode']==mode and r['tr_us']==tr)
                  for tr in (2,3,4)]
        x = [175,453,731]
        points = ' '.join(f'{a},{y(b):.4f}' for a,b in zip(x,values))
        svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3.5" fill="none"/>')
        label(126+i*305,92,('Independent planes','Strict bank ordering')[i],16,
              f'fill="{color}" font-weight="bold"')
        for xx,v in zip(x,values):
            yy=y(v)
            svg.append(f'<circle cx="{xx}" cy="{yy}" r="6" fill="{color}"/>' if not i else
                       f'<rect x="{xx-6}" y="{yy-6}" width="12" height="12" fill="{color}"/>')
            label(xx,yy+(25 if xx==175 and not i else -13),f'{v:,.0f}',16,
                  f'fill="{color}" text-anchor="middle" font-weight="bold"')
    svg.append(f'<path d="M102 {y(TARGET)} H824" stroke="#52657a" stroke-dasharray="6 5"/>')
    label(815,y(TARGET)+20,'38,000 QPS target',14,'fill="#52657a" text-anchor="end"')
    for i,t in enumerate((2,3,4)):
        label(175+278*i,423,f'{t} µs',16,'text-anchor="middle"')
    label(26,462,'At 2 µs, independent planes give 37,928 and 38,041 QPS. Only one pass clears the target.',16)
    return '\n'.join(svg+['</g></svg>',''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='run directory or receipt ZIP')
    parser.add_argument('output',type=Path,help='new output directory')
    parser.add_argument('--archive',action='store_true')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        folder = args.source
        if folder.is_file():
            folder = Path(tmp)
            with ZipFile(args.source) as z:
                require(sorted(z.namelist())==sorted(FILES),'archive contents')
                for name in FILES:
                    (folder/name).parent.mkdir(exist_ok=True,parents=True)
                    (folder/name).write_bytes(z.read(name))
        rows = analyse(folder)
        args.output.mkdir(parents=True,exist_ok=False)
        if args.archive:
            with ZipFile(args.output/'receipts.zip','x',compression=ZIP_DEFLATED) as z:
                for name in FILES:
                    z.write(folder/name,name)
        with (args.output/'summary.csv').open('x',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        (args.output/'sensitivity.svg').write_text(graph(rows))
        for a,b in zip(rows[::2],rows[1::2]):
            print(a['mode'],a['tr_us'],*[round(v['qps'],3) for v in (a,b)],
                  'pooled',round(2*Q*1000/(a['wall_ms']+b['wall_ms']),3))


if __name__=='__main__':
    main()
