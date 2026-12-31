"""Exercise reused output buffers, empty lists, last physical row and SQ overflow on CUDA."""
import cupy as cp
import numpy as np

from submit import FusedSubmit, N_META
from word_index import build


def main():
    host_pos = np.array([31,0,31,29_999_999,32], dtype="i4")
    offsets = np.array([0,0,3,3,5], dtype="i4")
    pos, meta = cp.asarray(host_pos), cp.zeros((N_META,4),"i4")
    planner = FusedSubmit()
    index = build(host_pos, offsets)
    pages = cp.empty(4,"i4")
    slots = cp.empty(7_500_000,"i4")
    masks = cp.empty(4,"u4")
    commands = cp.empty((4,4),"i4")
    bell = cp.empty(4,"i4")
    expected_pages = np.array([0,7,8,7_499_999])
    expected_masks = np.array([1,8,1,8])
    for indexed in (False, True):
        for epoch, count in enumerate((4,-4,0,4),start=1):
            slots.fill(-1)
            pages.fill(-1)
            commands.fill(-1)
            masks.fill(0)
            meta.fill(0)
            if count:
                meta[:3] = cp.asarray([[0,3,0,0],[0,2,0,3],[0,3,1,0]],dtype="i4")
            capacity = 3 if count<0 else 4
            outputs = (pages[:capacity],slots,masks[:capacity],commands[:capacity],bell,
                       cp.asarray([epoch],dtype="i4"))
            if indexed:
                planner.bits.fill(0)
                index.mark(meta,planner.bits)
                planner.finish(*outputs)
            else:
                planner.enqueue(meta,pos,*outputs)
            np.testing.assert_array_equal(bell.get(),[epoch,count,count,0])
            if count<=0:
                assert cp.all(slots==-1) and cp.all(commands==-1) and cp.all(pages==-1) and cp.all(masks==0)
            else:
                np.testing.assert_array_equal(pages.get(),expected_pages)
                np.testing.assert_array_equal(slots[cp.asarray(expected_pages)].get(),np.arange(4))
                np.testing.assert_array_equal(masks.get(),expected_masks)
                np.testing.assert_array_equal(commands[:,3].get(),np.full(4,epoch))
    print("CUDA boundaries passed for both submitters: empty, overflow, duplicate, first/last and reuse")


if __name__=="__main__":
    main()
