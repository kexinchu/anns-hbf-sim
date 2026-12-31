"""Stream-ordered GPU producer and device-memory test endpoint for the IVF read path."""
from pathlib import Path

import cupy as cp
import numpy as np


class PageQueue:
    def __init__(self, nslots, rows_per_page, first_cold_id, page_base, corpus_rows=30_000_000):
        if not 1 <= nslots <= 2048 or rows_per_page not in (4, 8):
            raise ValueError("expected at most 2048 input IDs and 4 or 8 records per page")
        if not (0 <= first_cold_id <= corpus_rows <= 2**31-1 and
                0 <= page_base < 2**31-(corpus_rows+rows_per_page-1)//rows_per_page):
            raise ValueError("invalid address geometry")
        self.nslots = nslots
        self.rows = rows_per_page
        self.capacity = max(256, 1 << (nslots-1).bit_length())
        self.geometry = tuple(map(np.int32, (nslots, self.capacity, rows_per_page,
                                            first_cold_id, page_base, corpus_rows)))
        self.slot = cp.zeros(nslots, dtype=cp.int32)
        self.desc = cp.empty((nslots,4), dtype=cp.int32)
        self.bell = cp.zeros(2,dtype=cp.int32)
        self.status = cp.zeros(1,dtype=cp.int32)
        self.completed = cp.zeros(nslots,dtype=cp.int32)
        source = Path(__file__).with_name("pages.cu").read_text()
        module = cp.RawModule(code=source, options=("-std=c++14",))
        self._plan = {np.dtype(t): module.get_function(f"plan{b}")
                      for t,b in (("int32",32), ("int64",64))}
        self._serve = module.get_function("serve")

    def submit(self, ids, epoch):
        if (ids.size != self.nslots or not ids.flags.c_contiguous or ids.dtype not in self._plan
                or not 0 < epoch < 2**31):
            raise ValueError("invalid GPU ID array or epoch")
        self._plan[ids.dtype]((1,), (256,), (ids, *self.geometry, np.int32(epoch),
                               self.slot, self.desc, self.bell, self.status))

    def fetch(self, backing_ids, backing_payload, stage, epoch, span=False):
        if (backing_ids.ndim!=1 or backing_ids.dtype!=np.int32 or not backing_ids.flags.c_contiguous
                or backing_payload.nbytes!=backing_ids.size*4096 or not backing_payload.flags.c_contiguous
                or stage.nbytes<self.nslots*4096 or not stage.flags.c_contiguous
                or backing_payload.data.ptr%16 or stage.data.ptr%16):
            raise ValueError("expected sorted int32 backing keys and aligned contiguous page storage")
        self._serve((self.nslots,), (128,), (self.desc, self.bell, np.int32(epoch),
                    np.int32(self.nslots), np.int32(self.rows), np.int32(span), backing_ids, np.int32(backing_ids.size),
                    backing_payload, stage, self.completed, self.status))
