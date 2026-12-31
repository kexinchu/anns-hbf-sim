"""Necessary conditions under the single-GPU, serial service path of E017."""
from baseline import *
if __name__=="__main__":
    out=[]
    for group,b,source in [("boundary",48,"edge-001"),("geometric",64,"gpu-001")]:
        stream,base,_=ceilings(group,b,source)
        qbatch=T/(2*ceil(1024/b))
        seq=np.load(E.parent/"E017_accelerator-scaling/results/ticks-001/raw/projections.npz")[group]
        d=np.load(IN/source/"raw/trace.npz")["data"]
        rows=(d[:,22 if b==48 else 2]==b)&(d[:,3]==0)
        tbase=seq[rows,:4].sum(1).mean()+.010
        assert abs(tbase-base["gpu_ms"])<1e-10
        assert abs(tbase+stream["overhead_ms"]-stream["gpu_ms"])<1e-10
        target=stream["qps"]*1.05
        peak=1e12/stream["useful_bytes_q"]
        allowed=qbatch*1e3/target
        required=qbatch*1e3/peak
        out.append(dict(b=b,q_per_batch=qbatch,H024_min_qps=target,H024_max_ms_batch=allowed,
              base_ms_batch=tbase,extra_budget_us=1e3*(allowed-tbase),
              after_E018_us=1e3*(allowed-stream["gpu_ms"]),H025_min_qps=peak,H025_min_cut_us=1e3*(tbase-required),
              no_media_no_extras_useful_gbs=base["gpu_only_useful_gbs"],
              no_media_keep_extras_useful_gbs=stream["gpu_only_useful_gbs"],
              E018_pool_limit_MiB=(7*GIB-stream["resident_bytes"]-stream["scratch_bytes"])/2**20))
    w=csv.DictWriter(sys.stdout,fieldnames=list(out[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(out)
