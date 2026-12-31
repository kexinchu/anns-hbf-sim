"""Audit all gates, times and metrics; optionally replay a projected variant's physical page events."""
import argparse
import csv
import hashlib
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from contracts import ROOT

E = ROOT/'experiments'
T057 = E/'E021_software-feed/verification'
sys.path.insert(0,str(T057))
import clock_check
from schedule import dispatch


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def set_clock(scratch):
    so = Path(scratch)/'ref.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(T057/'clock.cpp'),'-o',str(so)],check=True)
    fn = ctypes.CDLL(str(so)).inspect
    fn.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*4+[ctypes.c_int]+[ctypes.c_void_p]*3
    fn.restype = None
    clock_check.inspect_fn = lambda: fn


def limits():
    root = E/'E021_software-feed/results/confirm-001/raw'
    kinds = {'mark_pages','count_words','scan_blocks','emit_pages','mask_rows','submit_range'}
    fees = np.zeros(32)
    seen = [set() for _ in fees]
    for row in read(root/'kernels.csv'):
        if row['mode']=='span' and row['name'] in kinds:
            b = int(row['j'])
            fees[b] += 1000*float(row['scaled_ms'])
            seen[b].add(row['name'])
    assert all(k==kinds for k in seen)
    for row in read(root/'calibration.csv'):
        if row['mode']=='span':
            fees[int(row['j'])] *= min(1,float(row['wall_ms'])/float(row['dev_ms']))
    return fees


def audit(raw,heap=False):
    grid = read(raw/'passes.csv')
    bill = read(raw/'bills.csv')
    manifest = json.loads((raw/'replay_manifest.json').read_text())
    expected_delta=np.array([float(r['delta_us']) for r in sorted(
        (r for r in read(Path(manifest['delta_csv'])) if r['path']=='span'),key=lambda r:int(r['batch']))])
    assert expected_delta.shape==(32,)
    paired_root = Path(manifest['delta_csv']).parent
    mode = Path(manifest['delta_csv']).stem.removeprefix('deltas-')
    sources = json.loads((paired_root/'input.json').read_text())
    timing, = [Path(p) for p in sources if Path(p).name=='timing.csv']
    for file,sha in sources.items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha
    samples = {(int(r['j']),int(r['trial']),r['mode']):float(r['device_us']) for r in read(timing)}
    measured = [np.median([samples[j,t,mode+'_span']-samples[j,t,'old_span'] for t in range(7)]) for j in range(32)]
    np.testing.assert_array_equal(expected_delta,measured)
    info = json.loads((timing.parent/'summary.json').read_text())
    # Conservative deployment ledger retains the old page builder allocation.
    extra = 2*info['fused_scratch_bytes']
    if mode=='indexed':
        extra+=info['index_bytes']
    assert manifest['extra_bytes_w2']==extra
    lim=limits()
    ratios={'baseline':0.,'projected':14.56128/67,'half_projected':.5*14.56128/67,'unscaled':1.}
    archive=E/'E027_bandwidth-accounting/results/replay-001/raw/timeline.npz'
    records=read(E/'E025_shared-page/results/gpu-001/raw/counts.csv')
    original=sorted((r for r in records if r['mode']=='base'), key=lambda r:(int(r['b']),int(r['j'])))
    assert len(original)==64
    oracle={k:np.array([int(r[k]) for r in original]).reshape(2,32) for k in ('rows','records','span_rows','pages')}
    results={}
    with np.load(raw/'timeline.npz') as data, np.load(archive) as prior:
        previous = 'parallel_span'
        for scenario in set(r['scenario'] for r in grid):
            tag=scenario+'_span'
            charges = np.maximum(ratios[scenario]*expected_delta,-lim)
            meta=data[tag+'_meta']
            stages=data[tag+'_work']
            base_meta=prior[previous+'_meta'].copy()
            np.testing.assert_allclose(meta[:,4]*1000,base_meta[:,4]*1000+charges)
            base_meta[:,4]=meta[:,4]
            np.testing.assert_array_equal(base_meta,meta)
            np.testing.assert_array_equal(prior[previous+'_work'],stages)
            if scenario=='baseline':
                for suffix in ('','_stat','_meter'):
                    np.testing.assert_array_equal(prior[previous+suffix],data[tag+suffix])
            subset=[r for r in bill if r['scenario']==scenario]
            for b,r in enumerate(subset):
                assert b==int(r['batch']) and int(r['i'])==meta[b,0]
                assert abs(float(r['credit_limit_us'])-lim[b]) < 1e-7
                assert abs(float(r['charged_us'])-charges[b]) < 1e-7
            log,st=data[tag],data[tag+'_stat']
            elapsed=[];latency=[]
            for rep in range(2):
                b=slice(rep*16,(rep+1)*16); g=slice(rep*32,(rep+1)*32)
                lat,elapsed_ms,ordered=dispatch(rep,2048,4096,2,log[g],meta[b,4])
                np.testing.assert_array_equal(ordered[:,14],oracle['pages'][rep])
                np.testing.assert_array_equal(ordered[:,15],oracle['records'][rep])
                assert abs(elapsed_ms-st[rep,0]) < 1e-7
                assert int(st[rep,8])==oracle['pages'][rep].sum()
                assert int(st[rep,7])==20_000
                assert 0<=st[rep,1]<=st[rep,0]
                clock_check.eqt(ordered[:,8]-ordered[:,7],stages[g,0])
                clock_check.eqt(ordered[:,10]-ordered[:,9],stages[g,2])
                clock_check.eqt(ordered[:,9]-ordered[:,8],stages[g,1]+ordered[:,12],2)
                if heap and scenario=='projected':
                    assert clock_check.media(rep,2048,4096,'span',log[g],st[rep])==oracle['pages'][rep].sum()
                elapsed.append(elapsed_ms)
                latency.append(lat)
            for r in (x for x in grid if x['scenario']==scenario):
                reps = [0,1] if r['rep']=='both' else [int(r['rep'])]
                ms=sum(elapsed[i] for i in reps)
                active=st[reps,1].sum()
                lat=np.concatenate([latency[i] for i in reps])
                useful=1024*oracle['rows'][reps].sum()
                wire=1024*oracle['span_rows'][reps].sum()
                expected=dict(qps=len(lat)*64*1000/ms,mean_ms=lat.mean(),p99_ms=np.percentile(np.repeat(lat,64),99),
                              inflight_pct=active/ms*100,active_ms=active,useful_gbs=useful/ms/1e6,
                              wire_gbs=wire/ms/1e6,useful_active_gbs=useful/active/1e6,useful_bytes=useful,
                              wire_bytes=wire, pages=oracle['pages'][reps].sum(),scored=oracle['records'][reps].sum(),
                              recall=9735/10240, extra_bytes=0 if scenario=='baseline' else manifest['extra_bytes_w2'])
                for key,value in expected.items():
                    np.testing.assert_allclose(float(r[key]),value,rtol=1e-10,atol=1e-8,err_msg=key)
                assert int(r['memory_bytes'])==5_574_176_060+expected['extra_bytes']<=7*2**30
                if r['rep']=='both':
                    results[scenario]=dict(qps=expected['qps'],useful_gbs=expected['useful_gbs'],
                                           active_pct=expected['inflight_pct'],mean_ms=expected['mean_ms'],
                                           mean_charge_us=charges.mean(),clipped=int((ratios[scenario]*expected_delta< -lim).sum()))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',nargs='+',type=Path)
    p.add_argument('--heap',action='store_true',help='also run the E021 independent media heap for each projected input')
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        if a.heap:
            set_clock(scratch)
        print(json.dumps({str(d):audit(d,a.heap) for d in a.raw},indent=2))
