"""Replay the held-out physical page lists in the original reduced model, varying only QD."""
import csv
import ctypes as ct
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
NATIVE = ROOT / 'experiments/laion-ivf-rabitq/hbf_read_model.cpp'
ARCHIVE = ROOT / 'build/laion-ivf/strict256'
WORK = ROOT / 'build/qd30'
OUTPUT = Path(__file__).resolve().parents[1] / 'figure/hbf30_media.csv'


def open_model(qd):
    lib = WORK / f'read_qd{qd}.so'
    if not lib.exists() or lib.stat().st_mtime_ns < NATIVE.stat().st_mtime_ns:
        subprocess.run(['c++', '-O3', '-std=c++17', '-fPIC', '-shared', f'-DHBF_READ_QD={qd}',
                        str(NATIVE), '-o', str(lib)], check=True)
    model = ct.CDLL(str(lib))
    model.estimate.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_uint64)]
    model.estimate.restype = ct.c_uint64
    model.reset.argtypes = [ct.c_bool]
    model.reset.restype = None
    return model


def replay(model, qd, batch, short, exact):
    model.reset(True)
    times = np.zeros(2)
    pages = np.zeros(2, dtype=np.int64)
    senses = 0
    counts = (ct.c_uint64 * 2)()
    for start in range(0, len(short), batch):
        ids = short[start:start+batch]
        code = np.unique(ids[ids >= 6_500_000] // 8 + 7_500_000)
        raw = np.unique(exact[start:start+batch] // 4)
        for stage, numbers in enumerate((code, raw)):
            numbers = np.ascontiguousarray(numbers, dtype='int32')
            model.reset(False)
            times[stage] += model.estimate(numbers.ctypes.data, len(numbers), counts)
            pages[stage] += len(numbers)
            senses += counts[0]
    batches = len(short) // batch
    elapsed_ms = times / (batches * 1e9)
    result = dict(qd=qd, batch=batch, queries=len(short),
                  code_pages_per_query=pages[0]/len(short), raw_pages_per_query=pages[1]/len(short),
                  code_ms_per_batch=elapsed_ms[0], raw_ms_per_batch=elapsed_ms[1],
                  active_GBps=pages.sum()*4096/(times.sum()/1000), sense_fraction=senses/pages.sum())
    if qd == 8:
        old = json.loads((ARCHIVE / f'30m.hbf-256.{batch}.json').read_text())
        result['previous_QD8_media_ms']=old['media_ms']
        assert abs(elapsed_ms.sum()/old['media_ms'] - 1) < .002, (result, old['media_ms'])
    return result


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    short = np.load(ARCHIVE/'30m.p480.k512.short.npy')[256:]
    with np.load(ARCHIVE/'30m.p480.k512.final.npz') as data:
        exact = data['ids'][256:]
    assert short.shape==(1024,512) and exact.shape==(1024,256)
    rows=[]
    for qd in (8,16,32,64,128,256):
        model=open_model(qd)
        rows.extend(replay(model,qd,b,short,exact) for b in (1,2,4,8,16))
    with OUTPUT.open('w', newline='') as dest:
        writer=csv.DictWriter(dest,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row['batch']==4:
            print(f"QD {row['qd']:3}   {row['active_GBps']:.3f} GB/s   "
                  f"{row['code_ms_per_batch']+row['raw_ms_per_batch']:.4f} ms/batch")

if __name__=='__main__':
    main()
