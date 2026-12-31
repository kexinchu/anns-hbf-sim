"""Time the native NVMe reader on the actual per-query Top-256 and spill pages."""
import csv
import ctypes
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / 'build/laion-ivf/strict256'
DISK = Path(os.environ.get('ANN_NVME_DIR', '/data/laion-strict256'))
OUTPUT = Path(__file__).resolve().parent / 'figure/nvme_read_windows.csv'
PAGE = 4096


def read_bytes():
    fields = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    return int(fields['read_bytes'])


def measure(count, component, pages, filename):
    reader = ctypes.CDLL(str(ROOT / 'build/laion-ivf/scale/disk.so'))
    reader.disk_open.argtypes = [ctypes.c_char_p]
    reader.disk_read.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    buffer = np.empty((1 + max(map(len, pages))) * PAGE, dtype='u1')
    aligned = buffer.ctypes.data + (-buffer.ctypes.data) % PAGE
    calls = [(p.ctypes.data, len(p), aligned) for p in pages]
    err = reader.disk_open(os.fsencode(DISK / filename))
    if err:
        raise OSError(err, os.strerror(err))
    try:
        observations = []
        for rep in range(2):
            elapsed = tier_bytes = 0
            before = read_bytes()
            for args in calls:
                start = perf_counter_ns()
                err = reader.disk_read(*args)
                elapsed += perf_counter_ns() - start
                if err:
                    raise OSError(err, os.strerror(err))
                tier_bytes += args[1] * PAGE
            observations.append(dict(millions=count,component=component,pass_number=rep+1,
                                     queries=len(calls),requested_bytes=tier_bytes,
                                     process_read_bytes=read_bytes()-before,active_ms=elapsed/1e6,
                                     active_request_GBps=tier_bytes/elapsed))
        return observations
    finally:
        reader.disk_close()


def main():
    observations = []
    for count, probes in [(1,20), (10,200), (30,480)]:
        tag = f'{count}m'
        name = f'{tag}.p{probes}.k512.final.npz' if count == 30 else f'{tag}.p{probes}.shared.npz'
        with np.load(TRACE / name) as archive:
            rows = archive['ids'][256:]
        pages = [np.unique(row // 4).astype('i4') for row in rows]
        observations.extend(measure(count, 'exact', pages, f'{tag}.f16'))
        if count == 30:
            short = np.load(TRACE / f'{tag}.p{probes}.k512.short.npy')[256:]
            pages = [np.unique(row[row >= 6_500_000] // 8).astype('i4') for row in short]
            observations.extend(measure(count, 'spill', pages, f'{tag}.refine.pages'))
    with OUTPUT.open('w') as out:
        writer = csv.DictWriter(out, fieldnames=observations[0])
        writer.writeheader()
        writer.writerows(observations)


if __name__ == '__main__':
    main()
