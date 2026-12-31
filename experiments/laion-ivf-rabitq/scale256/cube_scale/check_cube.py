"""Independent finite-stage, saturation, and exact fast-path regression checks."""
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

import cube
sys.path.insert(0, str(cube.HERE.parent / 'qd30'))
from cube_bandwidth import balanced, finite_stage


def pack(pool, gpu, kinds):
    off = np.zeros((len(pool), len(kinds), 2), dtype='i8')
    tail = 0
    chunks = []
    for row, waves in enumerate(pool):
        for k, wave in enumerate(waves):
            off[row, k] = [tail, tail + len(wave)]
            tail += len(wave)
            chunks.append(wave)
    return cube.prepare(dict(wave_offsets=off, pages=np.concatenate(chunks).astype('i4'),
                             gpu_ms=np.asarray(gpu, dtype='f8'), kinds=np.asarray(kinds)))


def oracle_check():
    sample = Path('build/stronghbf/stages.b4.npz')
    with np.load(sample) as old:
        pool = [[old[f'{k}_pages'][left:right] for left,right in
                 zip(old[f'{k}_offsets'][:-1], old[f'{k}_offsets'][1:])] for k in ('code','raw')]
    assert len(pool[0]) == len(pool[1]) == 256
    d = pack(zip_pool := list(zip(*pool)), np.zeros((len(pool[0]), 3)), [0, 1])
    expected = np.asarray([[finite_stage(wave, 1250, 20000) for wave in waves] for waves in zip_pool])
    ticks = np.rint(d['media_ms'] * cube.TICKS_MS)
    np.testing.assert_array_equal(ticks, expected)
    r = pack([[np.arange(64_000)], [np.arange(256_000)]], np.zeros((2, 2)), [1])
    span = np.diff(r['media_ms'][:,0]).item() / 1000
    bw = (256000-64000)*4096/span/1e9
    reference = balanced(1250, 20000)
    assert abs(bw-reference) < .01
    return dict(finite_old_30m_b4_equal_ticks=len(expected.ravel()),
                old_code_us=d['media_ms'][:,0].mean()*1000, old_raw_us=d['media_ms'][:,1].mean()*1000,
                old_active_GBps=d['counts'].sum()*4096 / (d['media_ms'].sum()/1000) / 1e9,
                balanced_python_GBps=reference, balanced_native_GBps=bw)


def fast_check():
    rng = np.random.default_rng(177)
    # Data dependencies, a repeated hot sense unit, shared channel congestion,
    # one wave larger than the global QD, and trailing feedback padding.
    counts = [(1200,300,200), (300,1200,0), (21000,1200,80), (150,40,0)]
    pool = [[rng.integers(0,32000,count,dtype='i4') for count in row] for row in counts]
    pool[0][1][::11] = 16
    gpu = np.array([[.03,.02,.001,.02],[.04,.045,0,.12],[.03,.02,.02,.2],[.065,.02,0,.04]])
    d = pack(pool,gpu,[0,1,1])
    np.testing.assert_allclose(d['compute_ms'],gpu.sum(axis=1))
    stages = {}
    def recorder(slot, group, row, stage):
        stages.setdefault(group,[]).append(stage)
        return d['cpu_ticks'][row,stage]/cube.TICKS_MS
    seq = np.tile(np.arange(4), 5)
    rates = np.cumsum(np.tile([.02,.01,.2,.03,.15],4)).reshape(-1,1)
    original = d.dll
    tested = 0
    with tempfile.TemporaryDirectory(dir=cube.BUILD) as temp:
        src = (cube.HERE/'cube.cpp').read_text()
        expr = 'if(num==1 && ev.empty())'
        assert src.count(expr) == 1
        p = Path(temp)
        (p/'slow.cpp').write_text(src.replace(expr,'if(false)'))
        subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(p/'slow.cpp'),'-o',str(p/'slow.so')],check=True)
        slow = C.CDLL(str((p/'slow.so').resolve()))
        slow.cube_run.argtypes = original.cube_run.argtypes
        slow.cube_run.restype = original.cube_run.restype
        try:
            for workers,mode in [(1,'serial'),(3,'natural'),(3,'paired')]:
                for trim in [0,.2]:
                    d.dll = original
                    actual = cube.run(d,rates,seq,workers,mode,trim,True)
                    d.dll = slow
                    check = cube.run(d,rates,seq,workers,mode,trim,True)
                    for key in actual:
                        np.testing.assert_allclose(actual[key],check[key],rtol=1e-12,atol=1e-10,err_msg=key)
                    tested += 1
        finally:
            d.dll = original
    measured = cube.run(d,rates,seq,3,'natural',0,True,callback=recorder)
    assert measured['outstanding_max'] == 20000 and measured['known_max'] >= 21000
    assert measured['gpu_media_overlap'] > 0 and measured['dual_wall'] > 0
    for g,row in enumerate(seq):
        assert stages[g] == list(range(1+sum(c>0 for c in counts[row])))
    baseline = cube.run(d,rates,seq,3,'natural',0,True)
    for key in measured:
        np.testing.assert_allclose(baseline[key],measured[key],rtol=1e-12,atol=1e-10)
    no_code = pack([x[1:] for x in pool],gpu[:,1:], [1,1])
    nat = cube.run(no_code,rates,seq,3,'natural')
    assert nat == cube.run(no_code,rates,seq,3,'paired')
    return dict(fast_slow_identical_full_metric_cases=tested,callback_exact=True,
                no_code_pairing_identity=True,overlap_stress_max_outstanding=measured['outstanding_max'],
                overlap_stress_max_known=measured['known_max'])


if __name__ == '__main__':
    results = {**oracle_check(), **fast_check()}
    print(json.dumps(results,indent=2))
    (cube.BUILD/'controller_validation.json').write_text(json.dumps(results,indent=2)+'\n')
