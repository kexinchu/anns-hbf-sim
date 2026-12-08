"""Official cuVS C++ API via frozen bridge; runs on cloudsys01 GPU0."""
from pathlib import Path
import ctypes as C, csv, datetime, hashlib, json, os, struct, subprocess, time
import numpy as np
R=Path(__file__).resolve().parent
OLD=Path('/home/kec23008/anns-gpu-strong-20261106')
D=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/data')
def matrix(path,dtype='<f4'):
    with Path(path).open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(path,dtype=dtype,mode='r',offset=8,shape=(n,d))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def dump(name,obj):(R/name).write_text(json.dumps(obj,indent=2)+'\n')
def contexts():
    s=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).strip()
    return [dict(pid=int(a),MiB=int(b)) for line in s.splitlines() for a,b in [line.split(',')]]
def guard():
    foreign=[z for z in contexts() if z['pid']!=os.getpid()]
    if foreign:raise RuntimeError('GPU0 acquired by external process: '+str(foreign))
def main():
    assert not (R/'gpu_results.json').exists(),'Do not overwrite completed measurements'
    guard();start=time.time();x=matrix(D/'train.fbin');n,d=x.shape
    sets={sp:matrix(D/f'{sp}.fbin') for sp in ('tune','validation','test')}
    gts={sp:matrix(D/f'{sp}-gt.bin','<u4') for sp in sets}
    lib=C.CDLL(str(OLD/'libcuvs_bridge.so'))
    F=C.POINTER(C.c_float);I=C.POINTER(C.c_int64);S=C.POINTER(C.c_size_t)
    lib.cuvs_build.argtypes=[C.c_char_p,F,C.c_int64,C.c_int,C.c_int,C.c_int,C.c_char_p];lib.cuvs_build.restype=C.c_int
    lib.cuvs_open.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_int,C.c_int];lib.cuvs_open.restype=C.c_void_p
    lib.cuvs_search.argtypes=[C.c_void_p,F,C.c_int,C.c_int,C.c_int,C.c_int,I,F];lib.cuvs_search.restype=C.c_int
    lib.cuvs_close.argtypes=[C.c_void_p];lib.cuvs_error.restype=C.c_char_p
    lib.cuvs_rmm_stats.argtypes=[S,S,S,S];lib.cuvs_memory.argtypes=[S,S]
    lib.cuvs_budget_begin.argtypes=[C.c_size_t]
    def check(rc):
        if rc:raise RuntimeError(lib.cuvs_error().decode())
    # The old bridge defaults to a historical 2GiB envelope. Do not mistake
    # that inherited limit for the available 48GiB GPU or an algorithm failure.
    check(lib.cuvs_budget_begin(16*1024**3))
    builds=[];rows=[];traces={}
    for kind,code in [('pq',64),('pq',128),('rabitq',4),('rabitq',7)]:
        guard();name=f'{kind}{code}';path=R/f'{name}.cuvs';t=time.time()
        if not path.exists():check(lib.cuvs_build(kind.encode(),x.ctypes.data_as(F),n,d,1024,code,str(path).encode()))
        vals=[C.c_size_t() for _ in range(4)];lib.cuvs_rmm_stats(*(C.byref(z) for z in vals))
        builds.append(dict(name=name,seconds=time.time()-t,serialized_bytes=path.stat().st_size,
                           index_sha256=sha(path),RMM_peak=vals[1].value))
        print('built',builds[-1],flush=True)
        ptr=lib.cuvs_open(kind.encode(),str(path).encode(),d,128,512)
        if not ptr:raise RuntimeError(lib.cuvs_error().decode())
        try:
          for probes in (16,64,256,1024):
            for sp in ('tune','validation','test'):
                guard();qq=np.ascontiguousarray(sets[sp]);nn=len(qq)
                ids=np.empty((nn,512),np.int64);scores=np.empty((nn,512),np.float32)
                def search():
                    ts=time.perf_counter()
                    for lo in range(0,nn,128):
                        b=min(128,nn-lo)
                        check(lib.cuvs_search(ptr,qq[lo:].ctypes.data_as(F),b,512,probes,0,
                             ids[lo:].ctypes.data_as(I),scores[lo:].ctypes.data_as(F)))
                    return time.perf_counter()-ts
                search();times=[search() for _ in range(3)];guard()
                assert np.all((ids>=0)&(ids<n))
                assert all(len(set(rr))==512 for rr in ids)
                assert np.isfinite(scores).all()
                native_sorted=bool(np.all(scores[:,1:]>=scores[:,:-1]))
                order=np.argsort(scores,axis=1,kind='stable')
                ids=np.take_along_axis(ids,order,axis=1);scores=np.take_along_axis(scores,order,axis=1)
                np.savez_compressed(R/f'candidates-{name}-p{probes}-{sp}.npz',ids=ids,scores=scores,native_sorted=native_sorted)
                kth=np.square(x[gts[sp][:,9]].astype(np.float64)-qq.astype(np.float64)).sum(1)
                exact=np.empty_like(scores,dtype=np.float64)
                for lo in range(nn):exact[lo]=np.square(x[ids[lo]].astype(np.float64)-qq[lo].astype(np.float64)).sum(1)
                vals=[C.c_size_t() for _ in range(4)];lib.cuvs_rmm_stats(*(C.byref(z) for z in vals))
                used,total=C.c_size_t(),C.c_size_t();lib.cuvs_memory(C.byref(used),C.byref(total))
                for width in (10,16,32,64,128,256,512):
                    good=exact[:,:width]<=kth[:,None]+np.maximum(1e-12,abs(kth[:,None])*1e-10)
                    rec=np.minimum(10,good.sum(1))/10
                    pages=np.array([len(set((rr[:width]//(4096//(4*d))).tolist())) for rr in ids])
                    rows.append(dict(codec=name,probes=probes,split=sp,width=width,queries=nn,
                       mean_recall=float(rec.mean()),fraction_ge90=float((rec>=.9).mean()),
                       mean_raw_pages=float(pages.mean()),search512_wall_s_median=float(np.median(times)),
                       device_used_after_search=used.value,RMM_current=vals[0].value,RMM_peak=vals[1].value))
                # Width-10 compressed-only returns the same IDs, without raw reads.
                r=dict(rows[-7]);r.update(width=0,mean_raw_pages=0.);rows.append(r)
                traces[f'{name}_p{probes}_{sp}']=ids.copy()
                print(name,probes,sp,'recall@512',rows[-2]['mean_recall'],'direct',r['mean_recall'],
                      'search_s',np.median(times),flush=True)
        finally:lib.cuvs_close(ptr)
    selected=[]
    for target in (.95,.99):
      for mode in ('direct','rerank'):
        cal=[r for r in rows if r['split']=='tune' and r['mean_recall']>=target-1e-12 and
             ((r['width']==0) if mode=='direct' else r['width']>0)]
        if not cal:selected.append(dict(target=target,mode=mode,status='no_calibration_qualified_configuration'));continue
        # Search timing here is top-512 for all widths; page demand objective is
        # deliberately separate. It is not an end-to-end speed ranking.
        best=min(cal,key=lambda r:(r['mean_raw_pages'],r['search512_wall_s_median']))
        matched=[r for r in rows if (r['codec'],r['probes'],r['width'])==(best['codec'],best['probes'],best['width'])]
        selected.append(dict(target=target,mode=mode,calibration=best,all_splits=matched))
    np.savez_compressed(R/'gpu_candidates.npz',**traces)
    with (R/'gpu_configurations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump('gpu_results.json',dict(shape=[n,d],raw_bytes=n*d*4,builds=builds,selections=selected,
        cuvs='26.10 C++ official APIs via prior compiled bridge',GPU='RTX A6000 GPU0',
        bridge_sha256=sha(OLD/'libcuvs_bridge.so'),bridge_source_sha256=sha(OLD/'cuvs_bridge.cu'),
        query_hashes={s:sha(D/f'{s}.fbin') for s in sets},GT_hashes={s:sha(D/f'{s}-gt.bin') for s in sets},
        source=str((D/'train.fbin').resolve()),source_header_sha256=hashlib.sha256(bytes(x[:1024])).hexdigest(),
        source_size=(D/'train.fbin').stat().st_size,protocol_sha256=sha(R/'PROTOCOL.md'),elapsed_s=time.time()-start,
        limitations=['raw corpus fits physical GPU; no above-HBM claim','search wall includes host-device copies and synchronization',
         'all search timing uses top512; direct top10 needs separate timing','RMM peak cumulative across runs',
         'CPU exact rerank is quality/reference only, not SSD/HBF timing','no physical HBF','no online arrival model'],
        completed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print('DONE',time.time()-start,flush=True)
if __name__=='__main__':main()
