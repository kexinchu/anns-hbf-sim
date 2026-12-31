"""Verify the T148 clocks and control streams, then pool the two complete passes."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from record import E, ROOT, sha

sys.path.insert(0, str(E/'verification'))
from ledger import check_case, check_run, rows, T, N

CASES = ('list_fp32','list_half','list_gemm','tile_gemm','tile_half','list_equal')


def save_table(path, records):
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def load(p):
    return json.loads(p.read_text())


def main(rid,out):
    assert __debug__
    clock = E/'results'/rid
    manifest = check_run(clock)
    info = load(clock/'raw/inputs.json')
    assert info['protocol_sha'] == sha(E/'configs/list-order.md')
    gpu = E/'results'/info['gpu_run']
    check_run(gpu)
    ref = E/'results/stable-001'
    check_run(ref)
    assert info['binary'] == sha(ref/'raw/anns_sg3_replay')
    checks = load(gpu/'raw/checks.json')
    for p,h in checks['outputs'].items():
        assert sha(Path(p)) == h
    command_hash = {Path(p).name:h for p,h in checks['outputs'].items()}
    stable = load(E/'gpu/stable-001/summary.json')['outputs']
    maxima = []
    for rep in range(2):
        sq = np.memmap(ref/f'raw/input/commands{rep}.bin','<u4','r').reshape(-1,4)
        assert len(sq) == N and (sq[:,0]%64==0).all()
        pages = (sq[:,0]//64)*16+(sq[:,2]%16)
        maxima.append({span:int(np.bincount(pages%span).max()) for span in (16,256,2048)})
    common = rows(ref/'raw/input/fees.csv')
    windows,summary,full = [],[],{}
    for name in CASES:
        anchor = name == 'tile_gemm'
        base = ref/'raw/input' if anchor else clock/'raw'/name
        fees = rows(base/'fees.csv')
        assert len(fees)==64
        for a,b in zip(fees,common):
            assert all(a[k]==b[k] for k in b if k not in ('front_ticks','publish_ticks'))
            if name=='list_equal': assert a==b
        if not anchor:
            assert sha(base/'fees.csv')==sha(Path(info['external'])/name/'fees.csv')
        pair = []
        for rep in range(2):
            stream = f'commands{rep}.bin'
            if anchor:
                folder = ref/f'raw/plane-2-r{rep}'
                inp = base
            else:
                local = base/f'r{rep}'
                inp = Path(info['external'])/name
                folder = inp/f'r{rep}'
                receipt = load(local/'receipt.json')
                assert receipt['returncode']==0 and not receipt['stderr']
                assert manifest['started_at']<=receipt['started']<=receipt['finished']<=manifest['finished_at']
                assert receipt['command'][1:]==['--gpu-sq',str(inp),str(rep),'2','0',str(folder)]
                for p in ('stats.json','groups.csv','ack.u32','bells.csv'):
                    assert sha(folder/p)==receipt['outputs'][str(folder/p)]
                    if p in ('stats.json','groups.csv'): assert sha(folder/p)==sha(local/p)
            assert sha(inp/stream)==(stable if name.startswith('tile') else command_hash)[stream]
            stats = load(folder/'stats.json')
            assert stats['gpu_sq'] and not stats['live_bridge'] and stats['cq_retired']==N
            v = check_case(folder,stats,fees[32*rep:32*rep+32],rep,0,2,maxima[rep])
            pair.append(v)
            windows.append(dict(case=name,rep=rep,wall_ticks=v['ticks'],qps=v['qps'],mean_ms=v['mean_ms'],
                                p99_ms=v['p99_ms'],**{k+'_ms':t/T for k,t in v['parts_ticks'].items()}))
        full[name] = pair
        summary.append(dict(case=name,qps0=pair[0]['qps'],qps1=pair[1]['qps'],
                            pooled_qps=2048*1000*T/sum(x['ticks'] for x in pair),
                            both_38k=all(x['meets_38000'] for x in pair)))
    out.mkdir()
    save_table(out/'windows.csv', windows)
    save_table(out/'summary.csv', summary)
    (out/'verified.json').write_text(json.dumps(dict(clock=rid,run_sha=sha(clock/'run.json'),
        code=sha(Path(__file__)),ledger=sha(E/'verification/ledger.py'),windows=full),indent=2)+'\n')
    print((out/'summary.csv').read_text())


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
