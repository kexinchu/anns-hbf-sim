"""Replay three scheduling policies on the archived E039 executable source and identical SQ."""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from record import E, ROOT, now, sha, rel

out = Path(sys.argv[1]).resolve()
big = Path('/data/anns-hbf-e039-order') / out.parent.name
big.mkdir(exist_ok=False)
os.environ['TMPDIR'] = str(big)
source = E/'results/stable-001/raw/source/src'
inputs = Path('/data/anns-hbf-e039-order/order-clock-001/list_fp32')
baseline = E/'results/order-clock-001/raw/list_fp32'
lib = ROOT/'build-e039/eventlab/libhbf_eventlab.a'
inc = ROOT/'build-e039/eventlab-overlay/include'

def frozen(f, run):
    meta=json.loads((E/'results'/run/'run.json').read_text())
    assert meta['status']=='completed' and sha(f)==meta['raw_sha256'][rel(f)],f
    return f

for name in ['anns_sg3_replay.cpp', 'sg3_profile.hpp','sg3_mailbox.hpp','gpu_ftl.hpp']:
    frozen(source/name,'stable-001')
checks = json.loads(frozen(E/'results/order-gpu-001/raw/checks.json','order-gpu-001').read_text())
for rep in range(2):
    p=inputs/f'commands{rep}.bin'
    assert sha(p)==checks['outputs'][str(p.resolve())]
assert sha(inputs/'fees.csv')==sha(frozen(baseline/'fees.csv','order-clock-001'))
shutil.copyfile(E/'configs/pipeline.md',out/'protocol.md')
src=(source/'anns_sg3_replay.cpp').read_text()
def sub(a,b,count):
    global src
    assert src.count(a)==count
    src=src.replace(a,b)
sub('    U issue=0,published=0,finished=0,peak_sink=0;', '''    const U batches = std::stoul(std::getenv("E039_BATCHES"));
    const U groups = std::stoul(std::getenv("E039_GROUPS"));
    require((batches==1 || batches==2) && (groups==1 || groups==2),"invalid policy");
    U issue=0,published=0,finished=0,peak_sink=0;''',1)
sub('finished+2','finished+batches',3)
sub('slots<2','slots<groups',1)
sub('if(issue)base=std::max(base,g[issue-1].visible);','''if(issue)base=std::max(base,g[issue-1].visible);
            if(groups==1 && issue)base=std::max(base,release_at[(issue-1)%2]);''',1)
cpp=out/'scheduler.cpp'
cpp.write_text(src)
exe=big/'scheduler'
cmd=['/usr/bin/c++','-O3','-DNDEBUG','-std=gnu++20','-I'+str(source),'-I'+str(inc),str(cpp),str(lib),'-o',str(exe)]
subprocess.run(cmd,check=True)
files = [cpp,exe,lib,inputs/'fees.csv',inputs/'commands0.bin',inputs/'commands1.bin',*source.glob('*.hpp'),source/'anns_sg3_replay.cpp',*(x for x in inc.rglob('*') if x.is_file())]
(out/'build.json').write_text(json.dumps(dict(command=cmd,hashes={str(f):sha(f) for f in files}),indent=2)+'\n')
def run(job):
    w,g,r=job
    name=f'w{w}s{g}-r{r}'
    dest=big/name; dest.mkdir()
    audit=out/name;audit.mkdir()
    args=[str(exe),'--gpu-sq',str(inputs),str(r),'2','0',str(dest)]
    env={'E039_BATCHES':str(w),'E039_GROUPS':str(g)}
    start=now()
    rc=subprocess.run(args,env={**os.environ,**env},timeout=900)
    hashes={p.name:sha(p) for p in dest.iterdir()}
    receipt=dict(start=start,end=now(),command=args,env=env,rc=rc.returncode,hashes=hashes)
    (audit/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    rc.check_returncode()
    for f in ['groups.csv','stats.json']:shutil.copyfile(dest/f,audit/f)
    m=json.loads((audit/'stats.json').read_text())
    assert m['pages']==m['senses']==m['delivered']==m['cq_retired']==11559448 and m['drained']
    assert m['peak_slots']==g and m['peak_qd']<=20000 and m['peak_port']<=128
    if w==2:
        ref=json.loads(frozen(baseline/f'r{r}/receipt.json','order-clock-001').read_text())
        assert hashes=={Path(k).name:v for k,v in ref['outputs'].items()}
    print(name,1024*3e12/m['wall_ticks'],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for w,g in [(2,2),(1,1),(1,2)]:
        list(pool.map(run,[(w,g,rep) for rep in range(2)]))
