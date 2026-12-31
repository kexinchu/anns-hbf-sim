"""Two single-thread EventLab workers under the CPU reservation in record.py."""
from concurrent.futures import ThreadPoolExecutor
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from record import E,ROOT,sha,now,rel

def main(out,mode):
    assert __debug__ and mode in ('resident','residual','frozen','stable')
    gpu=E/'gpu'/('stable-001' if mode=='stable' else 'device-001')
    source=json.loads((gpu/'summary.json').read_text())
    assert source['status']=='completed'
    inp=out/'input'
    version=ROOT/'build-e039/anns_sg3_replay'
    exe=out/'anns_sg3_replay';shutil.copy2(version,exe)
    bill=E/'results/price-001/raw'/mode/'fees.csv' if mode!='frozen' else ROOT/'experiments/E038_anns-sg3-replay/results/input-001/raw/fees.csv'
    if mode=='stable':
        bill=E/'results/price-stable-001/raw/resident/fees.csv'
    images=[gpu/f'commands{i}.bin' for i in (0,1)]
    if mode!='frozen' and (not bill.exists() or not all(p.exists() for p in images)):
        from restore_inputs import recover_input
        recover_input(mode,inp)
    else:
        meta=json.loads((bill.parents[2 if mode!='frozen' else 1]/'run.json').read_text())
        assert meta['status']=='completed' and meta['raw_sha256'][rel(bill)]==sha(bill)
        inp.mkdir()
        shutil.copy2(bill,inp/'fees.csv')
        for f in images:
            assert sha(f)==source['outputs'][f.name]
            shutil.copy2(f,inp/f.name)
            assert sha(inp/f.name)==source['outputs'][f.name]
    (out/'inputs.json').write_text(json.dumps(dict(gpu=sha(gpu/'summary.json'),fees=sha(inp/'fees.csv'),
        price=rel(bill),binary=sha(exe),mode=mode),indent=2))
    def run(tr,strict,rep):
        tag=f'{"bank" if strict else "plane"}-{tr}-r{rep}'
        path=out/tag;path.mkdir()
        args=list(map(str,[exe,'--gpu-sq',inp,rep,tr,strict,path]))
        t=now()
        p=subprocess.run(args,text=True,capture_output=True,timeout=900)
        (path/'receipt.json').write_text(json.dumps(dict(command=args,started=t,finished=now(),
            returncode=p.returncode,stdout=p.stdout,stderr=p.stderr),indent=2))
        p.check_returncode()
        s=json.loads((path/'stats.json').read_text())
        assert s['drained'] and s['gpu_sq'] and not s['live_bridge'] and s['pages']==s['cq_retired']==s['delivered']==11559448
        assert s['peak_qd']<=20000 and s['peak_slots']==2 and s['peak_port']<=128
        assert s['peak_arb']<=(256 if strict else 2048)
        ack=np.memmap(path/'ack.u32','<u4','r')
        assert len(ack)==s['pages'] and np.all(ack<len(ack))
        assert np.all(np.bincount(ack)==1)
        assert np.all(ack<np.arange(len(ack),dtype='u4')+20000)
        if mode=='frozen':
            old=ROOT/'experiments/E038_anns-sg3-replay/results/matrix-001/raw'/tag
            assert sha(old/'groups.csv')==sha(path/'groups.csv')
            assert json.loads((old/'stats.json').read_text()).items() <= s.items()
        print(tag,s['wall_ticks'],1024*3e12/s['wall_ticks'],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for strict in ([0,1] if mode=='resident' else [0]):
            for tr in ([2,3,4] if mode=='resident' else [2]):
                jobs=[pool.submit(run,tr,strict,r) for r in (0,1)]
                for job in jobs:job.result()
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
