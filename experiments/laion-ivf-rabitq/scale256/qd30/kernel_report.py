"""Summarize per-microbatch CUDA kernel intervals captured with Nsight Systems."""
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

WORK=Path('build/qd30')
FIG=Path(__file__).resolve().parents[1]/'figure'


def union_ns(spans):
    duration=0
    last=0
    for start,end in sorted(spans):
        duration+=max(0,end-max(last,start))
        last=max(last,end)
    return duration


def main():
    record=json.loads((WORK/'kernel-profile.json').read_text())
    samples={(r['b'],r['start']):r for r in record['microbatches']}
    cx=sqlite3.connect(str(WORK/'kernel.sqlite'))
    marks=cx.execute("""SELECT n.start,n.end,COALESCE(n.text,s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
        WHERE COALESCE(n.text,s.value) LIKE 'qd30/b%' AND n.end IS NOT NULL""").fetchall()
    assert len(marks)==len(samples)
    rows=defaultdict(list)
    names_by_batch=defaultdict(Counter)
    for start,end,label in marks:
        _,group,i=label.split('/')
        b=int(group[1:])
        base=samples[b,int(i)]['base_nonmedia_ms']
        kernels=cx.execute("""SELECT k.start,k.end,s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
            WHERE k.start >= ? AND k.end <= ?""",(start,end)).fetchall()
        assert kernels
        kernel_ms=union_ns([(x,y) for x,y,_ in kernels])/1e6
        exact_ms=sum((y-x)/1e6 for x,y,name in kernels if name=='exact')
        for x,y,name in kernels:names_by_batch[b][name]+=(y-x)/1e6
        rows[b].append((base,kernel_ms,exact_ms,len(kernels)))
    stats=[]
    top=[]
    for b,data in sorted(rows.items()):
        base,kernel,exact,count=map(mean,zip(*data))
        assert len(data)==20 and exact>0
        stats.append(dict(batch=b,microbatches=len(data),peak_gib=record['peak_gib'],
                          unprofiled_nonmedia_ms=base,kernel_union_ms=kernel,
                          exact_kernel_ms=exact,kernel_fraction_of_unprofiled_nonmedia=kernel/base,
                          launches_per_batch=count))
        for name,ms in names_by_batch[b].most_common():
            top.append(dict(batch=b,kernel=name,total_kernel_ms=ms,max_samples=len(data)))
    for filename,values in [('hbf30_gpu_profile.csv',stats),('hbf30_gpu_kernels.csv',top)]:
        with (FIG/filename).open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=values[0].keys());w.writeheader();w.writerows(values)
    for r in stats:print(r)
if __name__=='__main__':main()
