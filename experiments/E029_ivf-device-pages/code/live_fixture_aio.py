"""Use an existing page_io.cpp AIO context to read the numpy mmap's own source file."""
import ctypes
import os

import numpy as np


class FixtureAIO:
    """One single-threaded instance per independent disk.so context and staging buffer."""
    def __init__(self, source, capacity, library):
        size = source.shape[0]
        if (source.offset != 0 or not source.flags.c_contiguous or
                source.nbytes != size * 4096 or source.strides[0] != 4096):
            raise ValueError("expected 4 KiB pages mapped from offset zero")
        self.size = size
        self.capacity = capacity
        self.library = library
        self.library.disk_close.argtypes = []
        self.library.disk_close.restype = None
        self.library.disk_open.argtypes = [ctypes.c_char_p]
        self.library.disk_open.restype = ctypes.c_int
        self.library.disk_read.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.library.disk_read.restype = ctypes.c_int
        self.allocation = np.empty(capacity * 4096 + 4095, dtype=np.uint8)
        start = (-self.allocation.ctypes.data) % 4096
        self.buffer = self.allocation[start:start + capacity * 4096].reshape(capacity, 4096)
        # Spill constructs these two contexts on an NVMe mirror. Reopen on the exact
        # file mapped by NumPy, keeping the GPU workload independent of mirror identity.
        self.library.disk_close()
        rc = self.library.disk_open(os.fsencode(source.filename))
        if rc:
            self.library.disk_close()
            raise OSError(rc, os.strerror(rc), source.filename)

    def read(self, pages):
        pages = np.asarray(pages)
        if (pages.ndim != 1 or pages.size > self.capacity or pages.dtype.kind not in "iu" or
                (pages.size and (pages.min() < 0 or pages.max() >= self.size))):
            raise ValueError("invalid source page IDs")
        ids = np.ascontiguousarray(pages, dtype=np.int32)
        result = self.buffer[:ids.size]
        if ids.size:
            rc = self.library.disk_read(ids.ctypes.data, ids.size, result.ctypes.data)
            if rc:
                raise OSError(rc, os.strerror(rc))
        return result
