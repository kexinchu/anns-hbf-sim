"""Stream-ordered SPANN read submission, sharing the E021 descriptor and doorbell ABI."""
from pathlib import Path

import cupy as cp
import numpy as np


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
N_META = 64 * 35
ROW_WORDS = 937500
ROW_BLOCKS = 3663

SOURCE_PATHS = [
    EXPERIMENTS/'laion-ivf-rabitq/tier-frontier/spann30_query.cu',
    EXPERIMENTS/'E008_gpu-single-copy/code/layout.cu',
    EXPERIMENTS/'E013_selective-return/code/select.cu',
    EXPERIMENTS/'E021_software-feed/code/front.cu',
    HERE/'submit.cu',
]


def module():
    return cp.RawModule(code='\n'.join(p.read_text() for p in SOURCE_PATHS),
                        options=('-std=c++17',))


class FusedSubmit:
    """Allocate once per in-flight producer. All methods may be called inside graph capture.

    meta is 2240 device int4s in E021 format, with zero lengths for unused lists.
    pos maps every posting to its corpus row in [0, 30M). The caller supplies
    device int32 pages[capacity], slot[7.5M], uint32 masks[capacity],
    int4 sq[capacity], int4 bell[1] and a positive device int32 epoch.
    Only allocated pages have a live slot. SQ y is the destination, z the
    completion count and w the epoch. A negative count reports overflow.
    """
    def __init__(self, kernels=None):
        kernels = module() if kernels is None else kernels
        self.bits = cp.empty(ROW_WORDS, 'u4')
        self.offsets = cp.empty(ROW_BLOCKS + 1, 'i4')
        self.size = self.offsets[ROW_BLOCKS:]
        self.device_bytes = self.bits.nbytes + self.offsets.nbytes
        self.mark = kernels.get_function('mark_physical_rows')
        self._count = kernels.get_function('count_page_groups')
        self._scan = kernels.get_function('scan_page_groups')
        self._emit = kernels.get_function('emit_page_ranges')
        self._publish = kernels.get_function('publish')

    def finish(self, pages, slot, masks, sq, bell, epoch, span=True):
        capacity = min(len(pages), len(sq), len(masks))
        self._count((ROW_BLOCKS,), (256,), (self.bits, self.offsets))
        self._scan((1,), (1024,), (self.offsets, np.int32(capacity)))
        self._emit((ROW_BLOCKS,), (256,), (self.bits, self.offsets, pages, slot, masks,
                                           sq, epoch, np.int32(span)))
        self._publish((1,), (1,), (self.size, bell, epoch))

    def enqueue(self, meta, pos, pages, slot, masks, sq, bell, epoch, span=True):
        self.bits.fill(0)
        self.mark((N_META,), (256,), (meta, pos, self.bits))
        self.finish(pages, slot, masks, sq, bell, epoch, span)
