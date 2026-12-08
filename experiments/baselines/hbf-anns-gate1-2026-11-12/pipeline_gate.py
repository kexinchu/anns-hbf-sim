"""Actual NVMe control: existing GPU producer + page cache + bounded async I/O."""
from pathlib import Path
import ctypes as C, csv, json, os, re, struct, subprocess, time
import numpy as np
from gpu_gate import matrix,sha,contexts,guard
R=Path(__file__).resolve().parent
OLD=Path('/home/kec23008/anns-gpu-strong-20261106')
D=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/data')
def main():
    native=json.loads((R/'gpu_results.json').read_text());x=matrix(D/'train.fbin');d=x.shape[1]
    results=[]
    choices=[s for s in native['selections'] if s.get('calibration')]
    for s in choices:
      z=s['calibration'];name=z['codec'];kind='rabitq' if name.startswith('rabitq') else 'pq'
      for split in ('validation','test'):
        qq=matrix(D/f'{split}.fbin');gt=matrix(D/f'{split}-gt.bin','<u4')
        kth=np.square(x[gt[:,9]].astype(np.float64)-qq.astype(np.float64)).sum(1)
        # Direct compressed search has no raw-page demand. Measure requested
        # top10 natively, rather than borrowing the top512 timing.
        if s['mode']=='direct':
          guard();lib=C.CDLL(str(OLD/'libcuvs_bridge.so'));F=C.POINTER(C.c_float);I=C.POINTER(C.c_int64)
          lib.cuvs_budget_begin.argtypes=[C.c_size_t];assert lib.cuvs_budget_begin(16*1024**3)==0
          lib.cuvs_open.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_int,C.c_int];lib.cuvs_open.restype=C.c_void_p
          lib.cuvs_search.argtypes=[C.c_void_p,F,C.c_int,C.c_int,C.c_int,C.c_int,I,F];lib.cuvs_close.argtypes=[C.c_void_p]
          p=lib.cuvs_open(kind.encode(),str(R/f'{name}.cuvs').encode(),d,128,10);assert p
          q=np.ascontiguousarray(qq);ids=np.empty((len(q),10),np.int64);ds=np.empty((len(q),10),np.float32)
          def search():
            t=time.perf_counter()
            for lo in range(0,len(q),128):
              b=min(128,len(q)-lo)
              assert lib.cuvs_search(p,q[lo:].ctypes.data_as(F),b,10,z['probes'],0,ids[lo:].ctypes.data_as(I),ds[lo:].ctypes.data_as(F))==0
            return time.perf_counter()-t
          search();times=[search() for _ in range(3)];guard()
          dist=np.square(x[ids].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(2)
          rec=(dist<=kth[:,None]+1e-10).mean(1)
          results.append(dict(target=s['target'],mode='direct',codec=name,probes=z['probes'],split=split,
             mean_recall=float(rec.mean()),fraction_ge90=float((rec>=.9).mean()),raw_reads=0,
             qps=len(q)/float(np.median(times)),search_wall_s=float(np.median(times)),
             qualification='native GPU batch128, H2D/D2H included; no online p99'))
          lib.cuvs_close(p)
          continue
        for strategy,B,T,cache in [('serial',1,1,0),('async',128,4,0),('async-cache',128,4,256)]:
          for repeat in range(3):
            guard();tag=f'{int(s["target"]*100)}-{split}-{strategy}-r{repeat}'
            prefix=R/tag
            cmd=[str(R/'pipeline_ssd'),kind,str(OLD/'libcuvs_bridge.so'),str(R/f'{name}.cuvs'),'-',
                 str(D/f'{split}.fbin'),str(D.parent/'exact.f32'),str(z['width']),str(B),str(T),
                 str(max(B,256 if strategy!='serial' else 1)),'0','0',str(z['probes']),'0','128',str(cache),str(prefix),'-']
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='0'
            t=time.monotonic();observations=[];rsspeak=0
            with prefix.with_suffix('.stdout').open('w') as so,prefix.with_suffix('.stderr').open('w') as se:
                child=subprocess.Popen(cmd,env=env,stdout=so,stderr=se)
                while child.poll() is None:
                    if time.monotonic()-t>180:child.kill();child.wait();raise RuntimeError('Owned pipeline timed out')
                    cc=contexts();observations.append(cc)
                    if any(c['pid'] not in (os.getpid(),child.pid) for c in cc):
                        child.kill();child.wait();raise RuntimeError('External GPU overlap; invalidate run')
                    try:
                        st=Path(f'/proc/{child.pid}/status').read_text()
                        rsspeak=max(rsspeak,int(re.search(r'VmRSS:\s+(\d+)',st)[1])*1024)
                    except (OSError,TypeError):pass
                    time.sleep(.1)
            stdout=prefix.with_suffix('.stdout').read_text();stderr=prefix.with_suffix('.stderr').read_text()
            if child.returncode:raise RuntimeError(stderr)
            answer=matrix(str(prefix)+'_ids.bin','<i4')
            assert (answer>=0).all() and (answer<len(x)).all() and all(len(set(a))==10 for a in answer)
            dist=np.square(x[answer].astype(np.float64)-qq[:,None,:].astype(np.float64)).sum(2)
            rec=(dist<=kth[:,None]+1e-10).mean(1)
            rr=list(csv.DictReader(Path(str(prefix)+'-queries.csv').open()))
            # Real page I/O count and separate stage occupancy, not HBF senses.
            io=sum(int(r['reads']) for r in rr);hits=sum(int(r['cache_hits']) for r in rr)
            values={k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',stdout.split('GPU_SCAN_RESULT')[-1])}
            assert int(values['reads'])==io and int(values['cache_hits'])==hits
            values.pop('cache_hits')
            r=dict(target=s['target'],mode='rerank',codec=name,probes=z['probes'],width=z['width'],
                   split=split,strategy=strategy,repeat=repeat,mean_recall=float(rec.mean()),fraction_ge90=float((rec>=.9).mean()),
                   raw_reads=io,cache_hits=hits,cache_payload_bytes=cache*1024**2,sampled_RSS_peak_bytes=rsspeak,
                   qualification='real NVMe O_DIRECT; CPU FP64 exact rerank; cached payload in host DRAM, not HBM; no HBF timing',**values)
            for col in ('nav_batch_ms','consumer_queue_ms','io_ms','exact_ms'):
                r['mean_'+col]=float(np.mean([float(a[col]) for a in rr]))
            results.append(r)
            print(json.dumps(r),flush=True)
            (R/'pipeline_results.partial.json').write_text(json.dumps(results,indent=2))
    (R/'pipeline_results.json').write_text(json.dumps(dict(results=results,
        sources=dict(pipeline_sha256=sha(R/'pipeline_ssd.cpp'),binary_sha256=sha(R/'pipeline_ssd')),
        limitations=['NVMe control is not a proxy for physical HBF','cache map/LRU allocator overhead not separately measured',
                     'no cross-worker in-flight miss merging; check whether concurrent duplicates matter',
                     'batch throughput runs are closed-loop; response quantiles are not offered-load SLO results',
                     'CPU rerank is different from an HBF near-memory or GPU exact-distance engine']),indent=2))
if __name__=='__main__':main()
