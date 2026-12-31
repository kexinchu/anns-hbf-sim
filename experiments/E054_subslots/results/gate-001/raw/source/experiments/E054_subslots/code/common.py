import csv, json, hashlib
from pathlib import Path
from record import ROOT,E,rel,sha
G=ROOT/'experiments/E039_gpu-ftl-sg3'
M=ROOT/'experiments/E046_motivation-sg3'
P=ROOT/'experiments/E053_slot-flow'
C=ROOT/'experiments/E047_h200-comparison'
BIG=ROOT/'build/e054-subslots'
OLD=Path('/data/anns-hbf-e039-order/order-clock-001/list_fp32')
TOTAL=1048576
SIZE=524288
TICKS=3_000_000
SAMPLES=1024
N=11559448
CUT=327680
FIXED=[2,3,4,8,16,32]
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,items):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
        w.writeheader();w.writerows(items)
def put(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def pinned(run,name):
    f=run/'raw'/name
    r=json.loads((run/'run.json').read_text())
    assert r['status']=='completed' and r['raw_sha256'][rel(f)]==sha(f),f
    return f
def source(rep):
    p=OLD/f'commands{rep}.bin'
    check=json.loads(pinned(G/'results/order-gpu-001','checks.json').read_text())
    assert sha(p)==check['outputs'][str(p.resolve())]
    return p
def plans(slots,fp=False):
    data=rows(pinned(P/'results/small-001','fit320/fees.csv'))
    n=[int(data[j]['pages'])+int(data[j+1]['pages']) for j in range(0,64,2)]
    assert n[:16]==n[16:] and sum(n[:16])==N
    grain=TOTAL//slots
    epoch=1;offset=0;groups=[]
    for k,count in enumerate(n[:16]):
        cursor=0;j=0
        while cursor<count:
            cap=CUT if slots==2 and not fp and j==0 else grain
            pages=min(cap,count-cursor)
            groups.append(dict(batch=k,group=j,epoch=epoch,slot=(epoch-1)%slots,
                               pages=pages,dest=(epoch-1)%slots*grain,offset=offset,within=cursor))
            offset+=pages;cursor+=pages;epoch+=1;j+=1
        assert slots!=2 or j==2
    assert offset==N
    return groups
