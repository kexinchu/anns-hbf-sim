"""Compile one E040 replay schedule using only verified GPU outputs."""
from pathlib import Path
from fractions import Fraction
import csv, json, hashlib

def table(folder,name,rep):
    run=json.loads((folder/'run.json').read_text())
    assert run['experiment_id']=='E040' and run['status']=='completed'
    path=folder/'raw'/name
    assert run['raw_sha256'][str(path.relative_to(folder.parents[3]))]==hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open() as f:return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f) if int(row['rep'])==rep]

def make(folder,rep,target):
    costs=table(folder,'cost.csv',rep)
    triggers=table(folder,'triggers.csv',rep)
    assert [r['epoch'] for r in costs]==list(range(1,33))
    assert len(triggers)==10 and len({(t['key']&63) for t in triggers})==10
    def ticks(x):
        assert x>=0
        return round(Fraction(x*3000*1456128,6700000))
    with target.open('x') as f:
        for r in costs:
            print(r['epoch'],ticks(r['publish_extra_ns']),ticks(r['cq_extra_ns']),file=f)
        print(len(triggers),file=f)
        for t in triggers:print(t['epoch'],t['key'],t['target'],file=f)

if __name__=='__main__':
    import sys
    make(Path(sys.argv[1]).resolve(),int(sys.argv[2]),Path(sys.argv[3]))
