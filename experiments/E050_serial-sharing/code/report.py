from analyze import *
from pathlib import Path
methods=['bang','spann','ivf','fusion','rummy']
names=dict(zip(methods,['BANG','SPANN','IVF–RaBitQ','FusionANNS 停排','RUMMY-style']))
def winners(tag):return {(r['method'],r['level']):r for r in read(A/(tag+'.csv'))}
def n(r,k):return float(r[k])
r=winners('best')
full=winners('full_fit')
grid=read(A/'grid.csv')
def formatted(x):
    k=['mean_ms','p99_ms','useful_GBs','wire_GBs','any_pct']
    return '| '+' | '.join([names[x['method']],x['level'],x['B'],f"{n(x,'recall')*100:.3f}%",f"{n(x,'vram_GiB'):.3f}",f"{n(x,'qps'):,.0f}",*[f"{n(x,f):,.3f}" for f in k[:2]],*[f"{n(x,f):,.2f}" for f in k[2:4]],f"{n(x,k[4]):.2f}%"])+' |'
def rows(v):return '\n'.join(formatted(v[m,l]) for m in methods for l in ['L0','L1'])
def heads(v):return '''| 方法 | 级别 | B | Recall@10 | GiB | QPS | 均值 ms | P99 ms | 有效 GB/s | 回传 GB/s | 供数时间 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''+rows(v)
counts=Counter(x['status'] for x in grid)
assert len(grid)==146 and len(r)==10
assert all(abs(n(x,'qps')-expected)<.51 for x,expected in [(r['bang','L0'],38721),(r['bang','L1'],36842),(r['spann','L0'],26191),(r['spann','L1'],27127)])
p=E/'README.md'
s=p.read_text().split('<!-- BEGIN TABLE -->')[0].rstrip()+'\n\n<!-- BEGIN TABLE -->\n'
after=p.read_text().split('<!-- END TABLE -->',1)[1]
s+=f"共 146 个主配置，平均延迟合格 {counts['pass']} 个，超时 {counts['latency']} 个，显存超限 {counts['vram']} 个。后者保留容量判定，未填虚构的时延。各方法各级在满足约束的已测批宽中取最高 QPS。\n\n"+heads(r)
p.write_text(s+'\n<!-- END TABLE -->'+after)
