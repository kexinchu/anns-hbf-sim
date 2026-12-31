"""Only CPU, 35 distinct, two duplicates and one empty check per input."""
import ctypes
from pathlib import Path

import numpy as np
from live_fixture_aio import FixtureAIO

base = Path("build/laion-ivf")
libs = (ctypes.CDLL(str((base/"strict256/code_disk.so").resolve())),
        ctypes.CDLL(str((base/"scale/disk.so").resolve())))
assert libs[0]._handle != libs[1]._handle
readers = []
for name, dtype, shape, lib in zip(("30m.refine.pages", "30m.f16"), ("u1", "f2"),
                                   ((3_750_000,4096),(7_500_000,4,512)),libs):
    source = np.memmap(base/"scale/data"/name,mode="r",dtype=dtype,shape=shape)
    readers.append((FixtureAIO(source,128,lib),source))
for reader,source in readers:
    middle = np.random.default_rng(31).integers(1,len(source)-1,33)
    pages = np.r_[len(source)-1,middle,0,middle[:2]]
    assert len(np.unique(pages))==35 and len(pages)==37
    data = reader.read(pages)
    ref = np.ascontiguousarray(source[pages]).view("u1").reshape(len(pages),4096)
    np.testing.assert_array_equal(data,ref)
    assert reader.read(np.empty(0,dtype="i8")).shape == (0,4096)
    try:
        reader.read(np.array([-1]))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid page was accepted")
    print(source.filename, len(data), data.nbytes, 'bytes matched native mmap')
for lib in libs:
    lib.disk_close()
