"""Quality-only extension: official higher precision and default fast modes.

External GPU contexts are allowed only below 2GiB combined; no isolated timing
or throughput claim is made. Never terminate an external process.
"""
from pathlib import Path
import ctypes as C,json,time
import numpy as np
from gpu_gate import matrix,sha,contexts
R=Path(__file__).resolve().parent;OLD=Path('/home/kec23008/anns-gpu-strong-20261106')
D=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/data')
def main():
    import os
    external=[c for c in contexts() if c['pid']!=os.getpid()]
    assert sum(c['MiB'] for c in external)<=2048,'Do not compete with a substantial GPU workload'
    x=matrix(D/'train.fbin');n,d=x.shape;lib=C.CDLL(str(OLD/'libcuvs_bridge.so'))
    F=C.POINTER(C.c_float);I=C.POINTER(C.c_int64);S=C.POINTER(C.c_size_t)
    lib.cuvs_budget_begin.argtypes=[C.c_size_t];lib.cuvs_error.restype=C.c_char_p
    lib.cuvs_build.argtypes=[C.c_char_p,F,C.c_int64,C.c_int,C.c_int,C.c_int,C.c_char_p]
    lib.cuvs_open.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_int,C.c_int];lib.cuvs_open.restype=C.c_void_p
    lib.cuvs_search.argtypes=[C.c_void_p,F,C.c_int,C.c_int,C.c_int,C.c_int,I,F]
    lib.cuvs_close.argtypes=[C.c_void_p];lib.cuvs_rmm_stats.argtypes=[S,S,S,S]
    def check(rc):
        if rc:raise RuntimeError(lib.cuvs_error().decode())
    check(lib.cuvs_budget_begin(16*1024**3));rows=[];selected=[]
    # 9 bits is supported by the pinned official source; 7 was not its limit.
    for bits in (4,7,9):
        path=R/f'rabitq{bits}.cuvs'
        if not path.exists():check(lib.cuvs_build(b'rabitq',x.ctypes.data_as(F),n,d,1024,bits,str(path).encode()))
        p=lib.cuvs_open(b'rabitq',str(path).encode(),d,128,64);assert p,lib.cuvs_error().decode()
        try:
          for mode in (2,3):
            for probes in (256,512,1024):
              # Tune only. Evaluation configs are selected below.
              for split in ('tune',):
                qq=np.ascontiguousarray(matrix(D/f'{split}.fbin'));gt=matrix(D/f'{split}-gt.bin','<u4')
                ids=np.empty((len(qq),64),np.int64);scores=np.empty((len(qq),64),np.float32)
                for lo in range(0,len(qq),128):
                    check(lib.cuvs_search(p,qq[lo:].ctypes.data_as(F),min(128,len(qq)-lo),64,probes,mode,ids[lo:].ctypes.data_as(I),scores[lo:].ctypes.data_as(F)))
                assert np.isfinite(scores).all() and np.all((ids>=0)&(ids<n))
                ids=np.take_along_axis(ids,np.argsort(scores,axis=1,kind='stable'),axis=1)
                kth=np.square(x[gt[:,9]].astype(np.float64)-qq.astype(np.float64)).sum(1)
                exact=np.square(x[ids].astype(np.float64)-qq[:,None,:].astype(np.float64)).sum(2)
                for width in (10,16,32,64):
                    rec=np.minimum(10,(exact[:,:width]<=kth[:,None]+1e-10).sum(1))/10
                    rows.append(dict(bits=bits,mode=mode,probes=probes,width=width,split=split,
                        recall=float(rec.mean()),fraction_ge90=float((rec>=.9).mean()),serialized_bytes=path.stat().st_size))
        finally:lib.cuvs_close(p)
        print('quality tuned bits',bits,flush=True)
    for target in (.95,.99):
      for direct in (True,False):
        eligible=[r for r in rows if r['recall']>=target-1e-12 and (r['width']==10 if direct else True)]
        if not eligible:selected.append(dict(target=target,direct=direct,status='no_tune_qualified_config'));continue
        # No timing selection on a shared GPU. Prefer smallest raw demand,
        # then least representation, then fewer probes and the default mode.
        best=min(eligible,key=lambda r:((0 if direct else r['width']),r['serialized_bytes'],r['probes'],r['mode']))
        path=R/f'rabitq{best["bits"]}.cuvs';p=lib.cuvs_open(b'rabitq',str(path).encode(),d,128,64);assert p
        ev=[]
        try:
          for split in ('validation','test'):
            qq=np.ascontiguousarray(matrix(D/f'{split}.fbin'));gt=matrix(D/f'{split}-gt.bin','<u4')
            k=10 if direct else best['width'];ids=np.empty((len(qq),k),np.int64);scores=np.empty((len(qq),k),np.float32)
            for lo in range(0,len(qq),128):check(lib.cuvs_search(p,qq[lo:].ctypes.data_as(F),min(128,len(qq)-lo),k,best['probes'],best['mode'],ids[lo:].ctypes.data_as(I),scores[lo:].ctypes.data_as(F)))
            kth=np.square(x[gt[:,9]].astype(np.float64)-qq.astype(np.float64)).sum(1)
            exact=np.square(x[ids].astype(np.float64)-qq[:,None,:].astype(np.float64)).sum(2)
            rec=np.minimum(10,(exact<=kth[:,None]+1e-10).sum(1))/10
            vals=[C.c_size_t() for _ in range(4)];lib.cuvs_rmm_stats(*(C.byref(z) for z in vals))
            ev.append(dict(split=split,recall=float(rec.mean()),fraction_ge90=float((rec>=.9).mean()),
                           raw_pages=0 if direct else float(np.mean([len(set(row//2)) for row in ids])),
                           RMM_current=vals[0].value,RMM_peak=vals[1].value))
            np.savez_compressed(R/f'quality-{target}-{direct}-{split}.npz',ids=ids,scores=scores)
        finally:lib.cuvs_close(p)
        selected.append(dict(target=target,direct=direct,calibration=best,evaluation=ev))
    result=dict(rows=rows,selections=selected,external_contexts_at_start=external,
                timing_valid=False,reason='quality-only, shared GPU; no QPS or latency inference',
                higher_precision_index_sha256=sha(R/'rabitq9.cuvs'),
                higher_precision_index_bytes=(R/'rabitq9.cuvs').stat().st_size,
                source='official cuVS26.10, pinned bridge; bits_per_dim<=9 supported',
                raw_corpus_fits_GPU=True)
    (R/'gpu_quality_extension.json').write_text(json.dumps(result,indent=2));print(json.dumps(selected,indent=2),flush=True)
if __name__=='__main__':main()
