import csv, json, hashlib
from pathlib import Path
from record import ROOT,E,rel,sha
G=ROOT/'experiments/E039_gpu-ftl-sg3'
M=ROOT/'experiments/E046_motivation-sg3'
P=ROOT/'experiments/E053_slot-flow'
C=ROOT/'experiments/E047_h200-comparison'
BIG=ROOT/'build/e056-phase'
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
A=ROOT/'experiments/E054_subslots'
old=A/'results/lead-001'
orig='k4l3'
def source(rep):
    p=ROOT/f'build/e054-subslots/gpu-001/k4/commands{rep}.bin'
    signed=json.loads(pinned(A/'results/gpu-001','checks.json').read_text())['sq']
    verified=json.loads(pinned(old,f'k4l3/r{rep}/receipt.json').read_text())['inputs']
    assert sha(p)==signed[str(p)]==verified[str(p)]
    return p
