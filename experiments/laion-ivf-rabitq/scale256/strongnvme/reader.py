import ctypes as c
import os
from pathlib import Path

OUT = Path('build/strongnvme')
TRACE = Path('build/laion-ivf/strict256')
DISK = Path(os.environ.get('ANN_NVME_DIR', 'build/laion-ivf/scale/data'))
PAGE = 4096
P = {1: 20, 10: 200, 30: 480}


def check(rc):
    if rc:
        raise OSError(rc, os.strerror(rc))


class DirectReader:
    def __init__(self, path, depth):
        ptr = c.c_void_p
        self.lib = c.CDLL(str(OUT / 'rolling.so'))
        self.lib.create_reader.argtypes = [c.c_char_p, c.POINTER(ptr)]
        self.lib.read_pages.argtypes = [ptr, ptr, c.c_int, ptr]
        self.lib.set_depth.argtypes = [ptr, c.c_int]
        self.lib.read_counters.argtypes = [ptr, c.POINTER(c.c_uint64)]
        self.lib.close_reader.argtypes = [ptr]
        self.handle = ptr()
        check(self.lib.create_reader(os.fsencode(path), c.byref(self.handle)))
        self.depth(depth)

    def depth(self, depth):
        check(self.lib.set_depth(self.handle, depth))

    def disk_read(self, ids, count, dest):
        return self.lib.read_pages(self.handle, ids, count, dest)

    def counters(self):
        result = (c.c_uint64 * 3)()
        self.lib.read_counters(self.handle, result)
        return tuple(result)

    def close(self):
        self.lib.close_reader(self.handle)


def process_reads():
    rows = dict(row.split(': ') for row in Path('/proc/self/io').read_text().splitlines())
    return int(rows['read_bytes'])
