"""Actual O_DIRECT replay of native GPU candidates; no GPU timing emulation."""
from pathlib import Path
import csv,json,re,subprocess
import numpy as np
from gpu_gate import matrix
R=Path(__file__).resolve().parent
D=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/data')
def main():
    ids=np.load(R/'candidates-rabitq7-p1024-test.npz')['ids'][:,:16].astype('<i4')
    with (R/'replay-ids.bin').open('wb') as f:np.array(ids.shape,dtype='<u4').tofile(f);ids.tofile(f)
    x=matrix(D/'train.fbin');q=matrix(D/'test.fbin');gt=matrix(D/'test-gt.bin','<u4')
    kth=np.square(x[gt[:,9]].astype(np.float64)-q.astype(np.float64)).sum(1)
    results=[]
    for repeat in range(3):
      for strategy,B,T,cache in [('serial',1,1,0),('async',128,4,0),('async-cache',128,4,256)]:
        prefix=R/f'replay-{strategy}-{repeat}'
        cmd=[str(R/'pipeline_ssd'),'mock','-','-','-',str(D/'test.fbin'),str(D.parent/'exact.f32'),
             '16',str(B),str(T),str(max(B,256 if strategy!='serial' else 1)),'0','0','1024','0','128',str(cache),str(prefix),str(R/'replay-ids.bin')]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=90)
        Path(str(prefix)+'.log').write_text(p.stdout+p.stderr)
        if p.returncode:raise RuntimeError(p.stderr)
        answer=matrix(str(prefix)+'_ids.bin','<i4')
        dist=np.square(x[answer].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(2)
        rec=(dist<=kth[:,None]+1e-10).mean(1)
        assert rec.mean()>=.99
        rr=list(csv.DictReader(Path(str(prefix)+'-queries.csv').open()))
        v={k:float(a) for k,a in re.findall(r'(\w+)=([\d.]+)',p.stdout.split('GPU_SCAN_RESULT')[-1])}
        assert v['reads']+v['cache_hits']==sum(len(set(row//2)) for row in ids)
        v.update(repeat=repeat,strategy=strategy,mean_recall=float(rec.mean()),GPU_queries=0,
                 qualification='NVMe exact-rerank replay only; candidates all known; excludes GPU scan and feedback')
        for col in ('io_ms','exact_ms','consumer_queue_ms'):
            v['mean_'+col]=float(np.mean([float(z[col]) for z in rr]))
        results.append(v);print(json.dumps(v),flush=True)
    pages=ids//2;dedup=[]
    for b in (1,4,16,128,256,1024):
        raw=sum(len(set(row)) for row in pages)
        unique=sum(len(set(pages[lo:lo+b].reshape(-1))) for lo in range(0,len(pages),b))
        dedup.append(dict(batch=b,raw_pages=raw,unique_pages=unique,max_fraction_saved=1-unique/raw))
    (R/'nvme_replay.json').write_text(json.dumps(dict(results=results,perfect_batch_dedup_bound=dedup,
        limitations=['no GPU producer overlap; all final IDs known','O_DIRECT is not physical NAND sense',
         'host DRAM cache, not HBM','no in-flight merge; even free whole-test future dedup has reported bound',
         'all queries ready; not offered-load p99']),indent=2))
if __name__=='__main__':main()
