"""Independent workload-count bounds. No completion timestamps are predicted here."""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import sys

from sample import HERE, COMMANDS, SHA, digest

GEOMETRIES = ((4,4),(4,16),(16,16))


def extract(out):
    """Optional regeneration from full untracked E032 workload, in one-batch chunks."""
    import numpy as np
    assert digest(COMMANDS) == SHA
    config = json.loads((HERE/'configs/inputs.json').read_text())
    data = np.memmap(COMMANDS, '<u4', 'r').reshape(-1,2)
    result = []
    start = 0
    for idx, rows in enumerate(config['batch_rows']):
        x, z = data[start:start+rows].T
        start += rows
        pages = x//64
        channel = z%16
        sizes = z//16
        assert np.all((sizes>=1) & ((x%64)+sizes*16<=64))
        assert int(pages.max()) < 4*4*256*512
        # Per channel counts retain every possible E032 transfer length.
        hist = np.bincount(channel*4+sizes-1,minlength=64)
        flat = pages*16+channel
        totals = dict(width=hist.tolist())
        for die, banks in GEOMETRIES:
            totals[f'bank_{die}_{banks}'] = np.bincount(flat%(16*die*banks),minlength=16*die*banks).tolist()
            for cores in [1,4]:
                key = channel*cores+(pages//banks)%cores
                totals[f'core_{die}_{banks}_{cores}'] = np.bincount(key,minlength=16*cores).tolist()
        if idx%16 == 0:
            combined = {k:np.zeros(len(v),dtype=np.int64) for k,v in totals.items()}
        for k, row in totals.items():
            combined[k] += row

        def compress(kind, i, record):
            maximum = {k:int(max(v)) for k,v in record.items() if k!='width'}
            result.append(dict(kind=kind,idx=i,maxima=maximum,width=[int(n) for n in record['width']]))
        compress('batch',idx,totals)
        if idx%16 == 15:
            compress('pass',idx//16,combined)
    assert start == len(data) == 31143678
    with out.open('x') as f:
        json.dump(dict(sha256=SHA,groups=result),f)
        f.write('\n')


def ceildiv(n,d):
    return (n+d-1)//d


def lower(g, die, banks, cores, rate, tr, mocs, mode):
    """All requests cold, exactly one sense per requested range, no other work."""
    core_ps = ceildiv(4096000, rate)
    n = sum(g['width'])
    w = sum(v*(j%4+1)*1024 for j,v in enumerate(g['width']))
    assert n > 0 and n*1024 <= w <= n*4096
    maxima = g['maxima']
    b = Counter(bank=maxima[f'bank_{die}_{banks}']*(tr+core_ps),
                core=maxima[f'core_{die}_{banks}_{cores}']*core_ps)
    page_ps = 0
    for i in range(16):
        counts = g['width'][i*4:i*4+4]
        cold = sum(counts)
        sectors = sum(n*(j+1)*16 for j,n in enumerate(counts))
        commands = sectors if mode=='split' else cold
        response = (sectors*ceildiv(64000,188) if mode=='split' else
                    sum(n*ceildiv((j+1)*1024000,188) for j,n in enumerate(counts)))
        # For each channel, count every command's own minimum time holding
        # credit, including the data-bearing transaction and any cache reads.
        occupied = cold*(tr+core_ps) + (commands-cold)*100 + commands*(163+100) + response
        b['mocs'] = max(b['mocs'], ceildiv(occupied,mocs))
        b['request'] = max(b['request'], commands*63)
        b['response'] = max(b['response'],response)
        page_ps += cold*(163+tr+core_ps+100)+response
    b['page_qd'] = ceildiv(page_ps,20000)
    return b


def derive(out):
    loads = json.loads((HERE/'configs/loads.json').read_text())
    assert loads['sha256']==SHA
    groups=loads['groups']
    assert sum(sum(g['width']) for g in groups if g['kind']=='pass') == 31143678
    assert sum(sum(n*(j%4+1)*1024 for j,n in enumerate(g['width'])) for g in groups if g['kind']=='pass') == 70922326016
    writer = None
    with out.open('x') as f:
        for (die,banks), cores, rate, tr, mocs, mode in product(
                GEOMETRIES,[1,4],[16,64,256],[1500000,2720000,20000000],[1,256,16384],['split','burst']):
            lower_by_pass, by_batch = [], []
            for g in groups:
                b=lower(g,die,banks,cores,rate,tr,mocs,mode)
                if g['kind']=='pass':
                    lower_by_pass.append(b)
                else:
                    by_batch.append(max(b.values()))
            total_ps=sum(max(x.values()) for x in lower_by_pass)
            row = dict(dies=die,banks=banks,physical_banks=16*die*banks,cores=cores,core_bytes_ns=rate,
                       tr_ps=tr,mocs=mocs,mode=mode,qd=20000,total_bound_ps=total_ps,
                       qps_upper=2048e12/total_ps,mean_ms_lower=sum(by_batch)/32e9,
                       excludes_34k=int(total_ps*34000>2048*10**12),excludes_10ms=int(sum(by_batch)>32*10**10),
                       limiting_pass0=max(lower_by_pass[0],key=lower_by_pass[0].get),
                       limiting_pass1=max(lower_by_pass[1],key=lower_by_pass[1].get))
            row.update({k+'_ps':sum(x[k] for x in lower_by_pass) for k in lower_by_pass[0]})
            if not writer:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__=='__main__':
    {'extract':extract,'derive':derive}[sys.argv[1]](Path(sys.argv[2]))
