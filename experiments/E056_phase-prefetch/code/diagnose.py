from concurrent.futures import ThreadPoolExecutor
import subprocess,sys
from common import *
out=Path(sys.argv[1])
src=pinned(E/'results/build-003','driver.cpp')
code=src.read_text().split('// One flow of ordered GPU calls.')[0]
assert len(code)<src.stat().st_size
cpp=out/'probe.cpp';exe=out/'probe'
cpp.write_text(code+(E/'code/diagnose.hpp').read_text())
cmd=json.loads(pinned(E/'results/build-003','build.json').read_text())['cmd']
cmd[cmd.index(str(src))]=str(cpp);cmd[-1]=str(exe)
subprocess.run(cmd,check=True)
def run(x):
    dev,run=x;name='guard2400w75xpaired'
    base=BIG/run/name/'r0'
    ref=json.loads(pinned(E/'results'/run,name+'/r0/receipt.json').read_text())['outputs']
    for f in ('send_dt.u32','ack.u32','ack_dt.u32'):assert sha(base/f)==ref[str(base/f)]
    args=list(map(str,[exe,dev,base/'send_dt.u32',source(0),base/'ack.u32',base/'ack_dt.u32']))
    r=subprocess.run(args,capture_output=True,text=True)
    print(r.stderr,r.stdout,flush=True)
    put(out/f'{dev}.json',dict(command=args,rc=r.returncode,stdout=r.stdout,stderr=r.stderr,inputs={k:sha(Path(k)) for k in args[2:]}))
    assert not r.returncode
    return r.stdout
with ThreadPoolExecutor(max_workers=2) as pool:
    lines=list(pool.map(run,[('calendar','paired-001'),('detailed','paired-detail-001')]))
(out/'arrivals.csv').write_text('backend,ack_index,ordinal,epoch,channel,media_ps,land_tick\n'+''.join(lines))
put(out/'build.json',dict(cmd=cmd,base=sha(src),binary=sha(exe)))
