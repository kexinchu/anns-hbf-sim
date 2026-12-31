"""Replay two original SQ streams with a new contiguous cut and the archived EventLab model."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, json, os, subprocess, shutil, sys
import numpy as np
from record import E, ROOT, now, rel, sha

G=ROOT/'experiments/E039_gpu-ftl-sg3'
M=ROOT/'experiments/E046_motivation-sg3'
SOURCE=G/'results/stable-001/raw/source/src'
BUILD=ROOT/'build-e039'
OLD=Path('/data/anns-hbf-e039-order/order-clock-001')
GRAIN=524288
TICKS_US=3_000_000

def frozen(run,path):
    f=run/'raw'/path
    m=json.loads((run/'run.json').read_text())
    assert m['status']=='completed' and sha(f)==m['raw_sha256'][rel(f)],f
    return f

def build(out,big):
    old=frozen(M/'results/wire64-001','clock.cpp')
    s=old.read_text()
    cond=' && (j || a.count==grain)'
    assert s.count(cond)==1
    new=out/'clock.cpp'; new.write_text(s.replace(cond,''))
    exe=big/'clock'
    lib=BUILD/'eventlab/libhbf_eventlab.a'
    inc=BUILD/'eventlab-overlay/include'
    files=[old,new,lib,*[SOURCE/s for s in ('sg3_profile.hpp','gpu_ftl.hpp','sg3_mailbox.hpp')],*(f for f in inc.rglob('*') if f.is_file())]
    pin=json.loads(frozen(M/'results/wire64-001','build.json').read_text())['hashes']
    for f in files:
        if f!=new: assert sha(f)==pin[str(f)],f
    cmd=['/usr/bin/c++','-O3','-DNDEBUG','-std=gnu++20','-I'+str(SOURCE),'-I'+str(inc),str(new),str(lib),'-o',str(exe)]
    subprocess.run(cmd,check=True)
    (out/'build.json').write_text(json.dumps(dict(cmd=cmd,hashes={str(f):sha(f) for f in [*files,exe]}),indent=2))
    return exe

def write_fees(root,target,cut,tax):
    with root.open() as f: rows=[{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)]
    assert len(rows)==64 and 0<cut<=GRAIN
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['pages']==GRAIN and a['group']==0 and b['group']==1
        moved=GRAIN-cut
        a['pages']-=moved
        b['pages']+=moved
        assert 0<b['pages']<=GRAIN
        for key in ('pre_ticks','free_ticks','busy_ticks','publish_ticks'):
            part=round(a[key]*moved/GRAIN)
            a[key]-=part
            b[key]+=part
        for g in (a,b): g['pre_ticks']+=round(tax*TICKS_US)
    with target.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
    if cut==GRAIN and tax==0: assert sha(target)==sha(root)
    return rows

def prepare(inp,rep,rows,check):
    file=OLD/'list_fp32'/f'commands{rep}.bin'
    assert sha(file)==check['outputs'][str(file.resolve())]
    old=np.memmap(file,mode='r',dtype='<u4').reshape(-1,4)
    path=inp/file.name
    if rows[0]['pages']==GRAIN: path.symlink_to(file)
    else:
        with path.open('xb') as fp:
            start=0
            for i in range(rep*32,(rep+1)*32,2):
                n,m=rows[i]['pages'],rows[i+1]['pages']
                v=old[start:start+n+m].copy()
                assert np.array_equal(v[:,1],np.arange(n+m)) and (v[:GRAIN,3]==i%32+1).all() and (v[GRAIN:,3]==i%32+2).all()
                v[n:,1]+=GRAIN-n
                v[n:,3]=i%32+2
                v.tofile(fp);start+=n+m
            assert start==len(old)==11_559_448
    return path

def case(out,big,exe,config):
    name,route,cut,tax=config.split(':')
    assert route in ('fp32','gemm')
    cut,tax=int(cut),float(tax)
    root=G/'results/order-clock-001'
    mode='list_'+route
    src=frozen(root,mode+'/fees.csv')
    target=out/name; target.mkdir()
    inp=big/name;inp.mkdir()
    rows=write_fees(src,target/'fees.csv',cut,tax)
    shutil.copyfile(target/'fees.csv',inp/'fees.csv')
    check=json.loads(frozen(G/'results/order-gpu-001','checks.json').read_text())
    (target/'config.json').write_text(json.dumps(dict(name=name,route=route,cut=cut,tax_us=tax,source=rel(src),source_sha=sha(src),external=str(inp)),indent=2))
    def one(rep):
        srcbin=prepare(inp,rep,rows,check)
        dest=inp/f'r{rep}'; sample=target/f'r{rep}';sample.mkdir()
        cmd=[str(exe),'--gpu-sq',str(inp),str(rep),'2','0',str(dest)]
        start=now()
        run=subprocess.run(cmd,capture_output=True,text=True)
        rec=dict(command=cmd,started=start,finished=now(),returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,inputs={str(f):sha(f) for f in [srcbin,inp/'fees.csv',exe]},outputs={str(f):sha(f) for f in dest.glob('*')})
        (sample/'receipt.json').write_text(json.dumps(rec,indent=2))
        run.check_returncode()
        for fn in ('groups.csv','stats.json'): shutil.copyfile(dest/fn,sample/fn)
        s=json.loads((sample/'stats.json').read_text())
        assert s['peak_qd']==20000 and s['drained'] and s['pages']==s['cq_retired']==s['delivered']==11_559_448
        if cut==GRAIN and tax==0:
            ref=root/'raw'/mode/f'r{rep}'
            old=json.loads(frozen(root,mode+f'/r{rep}/receipt.json').read_text())['outputs']
            for fn in ['groups.csv','bells.csv','ack.u32']:
                assert sha(dest/fn)==old[str(OLD/mode/f'r{rep}'/fn)]
            assert {k:v for k,v in s.items() if k!='wire_any_ps'}==json.loads((ref/'stats.json').read_text())
            if route=='fp32':assert s==json.loads(frozen(M/'results/wire64-001',f'r{rep}/stats.json').read_text())
        print(name,rep,s['wall_ticks'],round(1024*3e12/s['wall_ticks'],2),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,(0,1)))

def main():
    assert __debug__
    out=Path(sys.argv[1])
    big=Path('/data/anns-hbf-e053-'+out.parent.name)
    big.mkdir()
    exe=build(out,big)
    for spec in sys.argv[2:]:case(out,big,exe,spec)
if __name__=='__main__':main()
