import concurrent.futures
from record import *
G=ROOT/'experiments/E039_gpu-ftl-sg3'
U=ROOT/'experiments/E046_motivation-sg3'
S=G/'results/stable-001/raw/source/src'
INC=ROOT/'build-e039/eventlab-overlay/include'
LIB=ROOT/'build-e039/eventlab/libhbf_eventlab.a'
out=Path(sys.argv[1])
big=ROOT/'build'/'e047'/out.parent.name;big.mkdir(parents=True)
cpp=U/'results/wire64-001/raw/clock.cpp';exe=big/'clock'
subprocess.run(['/usr/bin/c++','-O3','-DNDEBUG','-std=gnu++20','-I'+str(S),'-I'+str(INC),str(cpp),str(LIB),'-o',str(exe)],check=True)
inp=Path('/data/anns-hbf-e039-order/order-clock-001/list_fp32')
ref=G/'results/order-clock-001/raw/list_fp32'
fees=inp/'fees.csv'
assert sha(fees)==sha(ref/'fees.csv')
checks=json.loads((G/'results/order-gpu-001/raw/checks.json').read_text())
def run(r):
    cmdfile=inp/f'commands{r}.bin'
    assert sha(cmdfile)==checks['outputs'][str(cmdfile.resolve())]
    target=big/f'r{r}'
    args=[str(exe),'--gpu-sq',str(inp),str(r),'2','0',str(target)]
    subprocess.run(args,check=True)
    src=ref/f'r{r}'; receipt=json.loads((src/'receipt.json').read_text())
    for fn in ('ack.u32','groups.csv','bells.csv'):
        assert sha(target/fn)==receipt['outputs'][str(inp/f'r{r}'/fn)]
    stats=json.loads((target/'stats.json').read_text())
    assert {k:v for k,v in stats.items() if k!='wire_any_ps'}==json.loads((src/'stats.json').read_text())
    d=out/f'r{r}'; d.mkdir()
    for fn in ('groups.csv','stats.json'):shutil.copy(target/fn,d)
    (d/'receipt.json').write_text(json.dumps(dict(cmd=args,sha256={str(f):sha(f) for f in [fees,cmdfile,*target.iterdir()]}),indent=2))
    assert stats==json.loads((U/'results/wire64-001/raw'/f'r{r}'/'stats.json').read_text())
    print(r,stats,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,[0,1]))
