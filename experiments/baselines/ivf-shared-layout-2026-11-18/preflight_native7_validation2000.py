"""SOURCE ONLY metadata/sample freeze; no query payload, codes, raw or GPU reads.
Freeze: authorized_preflight, source_sha256, inputs{path:sha}, routes, layout,
output fresh file. Fixed validation IDs0..1999 and seed20261130; no tuning.
"""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse, hashlib, json, resource, signal, socket
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2), b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',type=Path,required=True);args=ap.parse_args()
    assert socket.gethostname()=='kexin-server'
    F=json.loads(args.freeze.read_text());fh=sha(args.freeze)
    assert F['authorized_preflight'] is True and sha(__file__)==F['source_sha256']
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3));signal.alarm(900)
    assert set(F['inputs'])=={F['routes'],F['layout']}
    for p,h in F['inputs'].items():assert sha(p)==h
    route=np.load(F['routes']);layout=np.load(F['layout']);counts=layout['counts'].astype('i8')
    assert counts.shape==(1048576,) and np.all(counts>=0) and counts.sum()==1000000000
    ids=route['query_ids'];cells=route['probes']
    assert np.array_equal(ids,np.arange(2000)) and cells.shape==(2000,317) and cells.dtype.kind in 'ui'
    assert np.all(cells>=0) and np.all(cells<len(counts))
    sizes=[]
    for row in cells:
        assert len(np.unique(row))==317
        sizes.append(int(counts[row].sum()))
    assert min(sizes)>=50000,'N<R: stop protocol, do not silently cap R'
    order=sorted(range(2000),key=lambda q:(sizes[q],q));rng=np.random.default_rng(20261130)
    samples=[]
    for i in range(4):samples.extend(map(int,rng.choice(np.asarray(order[i*500:(i+1)*500]),8,replace=False)))
    assert len(set(samples))==32
    out=dict(complete=True,freeze_sha256=fh,source_sha256=F['source_sha256'],inputs=F['inputs'],query_ids=list(map(int,ids)),
             routed_counts=sizes,min_N=min(sizes),max_N=max(sizes),sum_N=sum(sizes),all_N_at_least_50000=True,
             producer_global_routed_bound=int(np.sort(counts)[-317:].sum()),
             R_values=[20000,30000,50000],seed=20261130,cpu_adc_sample_ids=samples,
             cpu_adc_sample_rule='Sort by(N,qid),4 successive500-ID strata,eight without replacement perstratum from one RNG',
             max_host_fullscore_bytes=4*max(sizes),max_host_score_plus_partition_bytes=8*max(sizes),
             bounded_selector_index_scratch_note='Additional O(R) collected int32 positions plus65536-element comparison/index chunks; no fullN tie-index array',
             uncompressed_allR_position_bytes=2000*(20000+30000+50000)*4,
             expected_code_file_bytes=[int(counts[d::2].sum())*7 for d in (0,1)],
             physical_code_paths=[f'/home/kexin/ivf-shared-layout-2026-11-18/resident7/geometry_codes_v1/codes7_file{d}.bin' for d in (0,1)],
             physical_raw_paths=[f'/home/kexin/ivf-shared-layout-2026-11-18/resident6/geometry_full1b_v1/raw_file{d}.bin' for d in (0,1)],
             scope='Existing validation2000 development metadata only. Actual7B build/audit/certificate and separate GPU authorization still required.')
    for p,h in F['inputs'].items():assert sha(p)==h
    assert sha(args.freeze)==fh and sha(__file__)==F['source_sha256']
    with Path(F['output']).open('x') as f:json.dump(out,f,indent=2);f.flush();os.fsync(f.fileno())

if __name__=='__main__':main()
