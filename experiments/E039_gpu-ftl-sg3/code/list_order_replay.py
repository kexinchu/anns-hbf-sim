"""Factor the E039 design into route pricing and two verified GPU submission orders."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import numpy as np
from record import E, ROOT, now, rel, sha

sys.path.insert(0, str(ROOT/'docs/research/hbf-gpu-ftl-audit-20261224'))
from audit import archived, charge, HASHES, old, table, ticks

ROUTES = {'fp32':'design-route-001', 'half':'host-route-half-002', 'gemm':'host-routegemm-002'}
CASES = ['list_gemm', 'list_equal', 'list_fp32', 'list_half', 'tile_half']


def write_csv(path, rows):
    with path.open('x', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def price(out, gpu):
    def local(run, name):
        return archived(ROOT, rel(E/'results'/run), name)
    checks = json.loads(local(gpu,'checks.json').read_text())
    timings = table(local(gpu,'timings.csv'))
    src = E/'gpu/stable-001'
    assert checks['stable_sha'] == sha(src/'summary.json')
    info = json.loads((src/'summary.json').read_text())
    for name,digest in checks['outputs'].items():
        assert sha(Path(name)) == digest
    for rep in range(2):
        cmd = f'commands{rep}.bin'
        assert sha(src/cmd) == info['outputs'][cmd]
    rankfile = E/'gpu/device-001/production.npz'
    assert sha(rankfile) == checks['input_sha'] == info['inputs_sha']
    with np.load(rankfile) as d, np.load(old(ROUTES['gemm'],'ranks.npz')) as a:
        for rep in range(2):
            np.testing.assert_array_equal(a[f'p{rep}'],d['rank'][16*rep:16*rep+16].reshape(1024,224))
        for run in ROUTES.values():
            with np.load(old(run,'ranks.npz')) as b:
                for s in ('cal','p0','p1'):
                    np.testing.assert_array_equal(a[s][:,:93],b[s][:,:93])
                    np.testing.assert_array_equal(a[s+'_seed'],b[s+'_seed'])
    fees = table(local('price-stable-001','resident/fees.csv'))
    parts = table(local('price-stable-001','resident/parts.csv'))
    routes = {mode:charge(run,['split','b']) for mode,run in ROUTES.items()}
    paired = {(int(r['rep']),int(r['batch']),int(r['group']),int(r['trial']),r['mode']):r for r in timings}
    assert len(paired) == len(timings) == 2*16*2*7*2
    assert len(fees) == len(parts) == 64
    deltas = []
    bills = {c:[] for c in CASES}
    for i,(f,p) in enumerate(zip(fees,parts)):
        r,k,j = (int(f[key]) for key in ('rep','batch','group'))
        assert 32*r+2*k+j == i and all(f[key]==p[key] for key in ('rep','batch','group','pages'))
        def delta(field):
            return median(int(paired[r,k,j,t,'list'][field])-int(paired[r,k,j,t,'tile'][field])
                          for t in range(6))*14.56128/67/1e6
        front, pub = delta('front_ns'),delta('publish_ns')
        rt = {key:(0.0 if j else vals[f'p{r}',str(k)]) for key,vals in routes.items()}
        setup, build, publish = (float(p[x+'_ms']) for x in ('setup','build','publish'))
        assert rt['gemm'] == float(p['gemm_ms'])
        assert ticks(setup+rt['gemm']+build)==int(f['front_ticks']) and ticks(publish)==int(f['publish_ticks'])
        assert (build+front>0 if not j else build+front==0) and publish+pub>0
        deltas.append(dict(rep=r,batch=k,group=j,front_diff_ms=front,publish_diff_ms=pub,**rt))
        for case in CASES:
            mode, route = case.split('_')
            row = dict(f)
            if route != 'equal':
                row['front_ticks'] = ticks(setup+rt[route]+build+(front if mode=='list' else 0))
                row['publish_ticks'] = ticks(publish+(pub if mode=='list' else 0))
            bills[case].append(row)
    write_csv(out/'price_changes.csv', deltas)
    for name,rows in bills.items():
        (out/name).mkdir()
        write_csv(out/name/'fees.csv',rows)
    assert sha(out/'list_equal/fees.csv') == sha(local('price-stable-001','resident/fees.csv'))
    return {Path(path).name:Path(path) for path in checks['outputs']}


def main(out,gpu):
    assert __debug__
    files = price(out,gpu)
    exe = ROOT/'build-e039/anns_sg3_replay'
    base = E/'results/stable-001'
    assert sha(exe)==json.loads((base/'raw/inputs.json').read_text())['binary']
    big = Path('/data/anns-hbf-e039-order') / out.parent.name
    big.mkdir(parents=True,exist_ok=False)
    details = dict(gpu_run=gpu,binary=sha(exe),inputs=HASHES,external=str(big),
                   protocol_sha=sha(E/'configs/list-order.md'),
                   audit_sha=sha(ROOT/'docs/research/hbf-gpu-ftl-audit-20261224/audit.py'))
    (out/'inputs.json').write_text(json.dumps(details,indent=2)+'\n')
    for case in CASES:
        inp = big/case
        inp.mkdir()
        shutil.copyfile(out/case/'fees.csv',inp/'fees.csv')
        for name,path in files.items():
            (inp/name).symlink_to(path if case.startswith('list') else E/'gpu/stable-001'/name)
    def run(job):
        case,rep = job
        folder = out/case/f'r{rep}'
        folder.mkdir()
        dest = big/case/f'r{rep}'
        dest.mkdir()
        args = list(map(str,[exe,'--gpu-sq',big/case,rep,2,0,dest]))
        start = now()
        p = subprocess.run(args,text=True,capture_output=True,timeout=900)
        receipt = dict(command=args,started=start,finished=now(),returncode=p.returncode,
                       stdout=p.stdout,stderr=p.stderr,outputs={str(x):sha(x) for x in sorted(dest.iterdir())})
        (folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        p.check_returncode()
        for name in ('groups.csv','stats.json'):
            shutil.copyfile(dest/name,folder/name)
        stats = json.loads((folder/'stats.json').read_text())
        assert stats['drained'] and stats['gpu_sq'] and not stats['live_bridge']
        assert stats['pages']==stats['cq_retired']==stats['delivered']==11559448
        assert stats['peak_qd']<=20000 and stats['peak_slots']==2 and stats['peak_port']<=128
        assert (stats['tr_us'],stats['strict'],stats['prefix'],stats['rep'])==(2,0,0,rep)
        print(case,rep,stats['wall_ticks'],1024*3e12/stats['wall_ticks'],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,[(case,r) for case in CASES for r in (0,1)]))
    assert sha(exe)==details['binary']

if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2])
