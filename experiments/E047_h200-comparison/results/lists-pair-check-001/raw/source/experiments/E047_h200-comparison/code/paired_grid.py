"""Full SPANN best-shape check with pooled and split timing medians."""
from record import *
from grid import data
import concurrent.futures as cf
out=Path(sys.argv[1])
src=E/'results'/sys.argv[2]/'raw'
exe=E/'results/build-001/raw/replay'
assert json.loads((src.parent/'run.json').read_text())['status']=='completed'
print(exe,sha(exe),flush=True)
jobs=[]
for label in ['','repeat1','repeat2']:
    root=out/label;root.mkdir(exist_ok=True)
    files=sorted((src/label/'traces').glob('spann_b*.npz'))
    assert len(files)==8
    manifest=[]
    for f in files:
        B=int(f.stem.split('_b')[1]);prior=B in [48,64,96,128]
        h=data(root,f,'sq-lists-002' if prior else 'sq-mixed-001')
        parent='sweep-spann-001' if prior else 'sweep-mixed-001'
        orig=json.loads((E/'results'/parent/'raw'/f'{f.stem}.json').read_text())
        for k in ['B','recall','npages','useful','private','sqcq','packed']:assert h[k]==orig[k],(B,k,h[k],orig[k])
        if h['shared']!=orig['shared']:print('shared',B,orig['shared'],h['shared'])
        for w in ([2] if label else [1,2,3,4,6,8,16]):
            n=h['shared']+w*(h['private']+h['sqcq']);name=f.stem+f'_w{w}'
            reason='vram' if n>7*2**30 else 'window' if w>h['nb'] else ''
            manifest.append(dict(name=h['name'],W=w,vram=n,label=name,invalid=reason))
            if not reason:
                jobs.append((root,name,[str(exe),str(root/(f.stem+'.txt')),h['sq_file'],str(w),'fast']))
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
def run(job):
    root,name,args=job
    stats=subprocess.check_output(args);(root/(name+'.json')).write_bytes(stats)
    v=json.loads(stats)
    print(root.name,name,round(1024*3e12/v['wall'],3),round(300*v['wire_any_ps']/v['wall'],4),flush=True)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(run,jobs))
