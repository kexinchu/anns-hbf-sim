"""Paired on-demand refresh experiment using the frozen Top-256 open-arrival calibration."""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sweep_refresh import fields, quantile

extra = ['eligible','early','full_hidden','hidden_ms','pending','fallback','wasted']
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('previous',type=Path)
p.add_argument('out',type=Path)
p.add_argument('--folder',default='main')
p.add_argument('--models',nargs='+',choices=('fixed','shared'),default=['fixed','shared'])
p.add_argument('--modes',nargs='+',default=['eager','demand','predict','predict-demand','predict-search','predict-oracle'])
p.add_argument('--rates',type=int,nargs='+',required=True)
p.add_argument('--threshold',type=int,default=1_000_000)
p.add_argument('--ms',type=float,default=27.3)
p.add_argument('--seeds',type=int,default=8)
p.add_argument('--cold',action='store_true')
p.add_argument('--layouts',nargs='+',choices=('stripe','pca'),default=['stripe','pca'])
a=p.parse_args()
out=a.out/a.folder
out.mkdir(parents=True,exist_ok=True)
def trial(args):
    model,layout,mode,seed=args
    tag=f'{model}-{layout}-{mode}'
    src=a.previous if model=='fixed' else a.previous/'shared-budget'
    stage=int(layout=='pca')
    cmd=[a.out/'refresh_open',src,layout,str(a.threshold),str(a.ms),str(stage),str(seed),'32768',
         ','.join(map(str,a.rates)),out/f'{tag}-s{seed}.bins',mode]
    data=subprocess.check_output(cmd,text=True)
    (out/f'{tag}-s{seed}.csv').write_text(','.join(fields+extra)+'\n'+data)
    return tag,list(csv.DictReader(data.splitlines(),fieldnames=fields+extra)),np.fromfile(cmd[-2],'<u4').reshape(-1,14000)
seeds=[0] if a.cold else range(1,a.seeds+1)
work=[(m,l,t,i) for m in a.models for l in a.layouts for t in a.modes for i in seeds]
results={}
with ThreadPoolExecutor(max_workers=8) as ex:
    for tag,rows,hists in ex.map(trial,work):
        for r,h in zip(rows,hists):
            key=tag,int(r['rate'])
            if key not in results:results[key]=(np.zeros(14000,'u8'),[])
            counts,records=results[key]
            assert h.sum()==1027616
            counts+=h
            records.append(r)
        print(tag,rows[0]['seed'],flush=True)
rows=[]
for (arm,rate),(h,records) in results.items():
    row=dict(arm=arm,rate=rate,p99_ms=quantile(h,.99),p999_ms=quantile(h,.999),
             output_qps=np.mean([float(r['output_qps']) for r in records]))
    for k in ['refreshes','staged','senses']+extra:
        row[k]=sum(float(r[k]) for r in records)
    rows.append(row)
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
