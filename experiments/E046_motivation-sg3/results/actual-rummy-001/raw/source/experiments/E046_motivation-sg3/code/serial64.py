from build import *
import concurrent.futures
out=Path(sys.argv[1])
big=BIG/out.parent.name;big.mkdir()
archive=G/'results/pipeline-001'
src=archive/'raw/scheduler.cpp'
assert sha(src)==json.loads((archive/'run.json').read_text())['raw_sha256'][rel(src)]
# Replace just StaticBurstStream with the already matched observer from wire64.
observer=E/'results/wire64-001/raw/clock.cpp'
p=observer.read_text().split('struct Group {')[0]
assert (S/'anns_sg3_replay.cpp').read_text().split('struct Group {')[0]==src.read_text().split('struct Group {')[0]
cpp=out/'serial.cpp'
cpp.write_text(p+'struct Group {'+src.read_text().split('struct Group {')[1])
exe=big/'clock'
cmd=['/usr/bin/c++','-O3','-DNDEBUG','-std=gnu++20','-I'+str(S),'-I'+str(INC),str(cpp),str(LIB),'-o',str(exe)]
subprocess.run(cmd,check=True)
inp=Path('/data/anns-hbf-e039-order/order-clock-001/list_fp32')
files=[observer,cpp,src,exe,LIB,inp/'fees.csv',inp/'commands0.bin',inp/'commands1.bin']
(out/'build.json').write_text(json.dumps(dict(command=cmd,hashes={str(f):sha(f) for f in files}),indent=2))
def run(name):
    ref=archive/'raw'/name
    receipt=json.loads((ref/'receipt.json').read_text())
    dest=big/name
    cmd=[str(exe),'--gpu-sq',str(inp),name[-1],'2','0',str(dest)]
    subprocess.run(cmd,check=True,env={**os.environ,**receipt['env']})
    stats=json.loads((dest/'stats.json').read_text())
    assert {k:v for k,v in stats.items() if k!='wire_any_ps'}==json.loads((ref/'stats.json').read_text())
    for fn in ['ack.u32','groups.csv','bells.csv']:assert sha(dest/fn)==receipt['hashes'][fn]
    d=out/name;d.mkdir()
    for fn in ['groups.csv','stats.json']:shutil.copy(dest/fn,d)
    (d/'receipt.json').write_text(json.dumps(dict(cmd=cmd,env=receipt['env'],hashes={f.name:sha(f) for f in dest.iterdir()}),indent=2))
    print(name,stats['wire_any_ps'],stats['wall_ticks'],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(run,[f'w1s{s}-r{r}' for r in (0,1) for s in (1,2)]))
