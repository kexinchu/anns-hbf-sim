"""Rerank real candidates after both new SQ paths and the original SQ return their rows."""
import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np

from gpu import BASE, N_META, ORACLES, Paired, RAW, active, digest, physical_index, ranks
from bench import answers, q
from submit import module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with np.load(BASE/"directory.npz") as f:
        offsets = f["record_offsets"].astype("i4")
        counts = f["counts"]
    positions, inverse = physical_index(offsets)
    for lo, hi in zip(offsets, offsets[1:]):
        positions[lo:hi].sort()
    driver = Paired(positions, offsets, indexed=True)
    score = module().get_function("head_scores")  # Repository's warp sqdist, arbitrary gather indices.
    modes = ("old_span", "fused_span", "indexed_span")
    driver.capture(modes)
    corpus = np.memmap(RAW, "<f2", "r", shape=(30_000_000, 512))
    result = []
    with np.load(ORACLES/"trace.npz") as trace:
        assert trace["modes"][0]=="base"
        keys = trace["keys"][:,0]
    # A fixed pair from the first batch of pass 1 and last batch of pass 2.
    for batch, lanes in ((0,(0,36)), (31,(9,63))):
        batch_slice = slice(batch*64, (batch+1)*64)
        selected = active[batch_slice]
        heads = ranks[batch_slice][selected]
        meta = np.zeros((N_META,4), "i4")
        meta[:len(heads)] = np.column_stack((np.zeros(len(heads)),counts[heads],
                                             np.nonzero(selected)[0],offsets[heads]))
        driver.meta.set(meta)
        for lane in lanes:
            ix = batch*64+lane
            query = cp.asarray(q[ix%1024])
            selected_heads = ranks[ix][active[ix]]
            rows = np.concatenate([positions[offsets[h]:offsets[h+1]] for h in selected_heads])
            page_ids, page_lookup = np.unique(rows>>2, return_inverse=True)
            page_ids = page_ids.astype("i4")
            source = cp.asarray(np.ascontiguousarray(corpus[inverse[page_ids[:,None]*4+np.arange(4)]]))
            order = cp.asarray(page_lookup*4+(rows&3), dtype="u4")
            device_pages = cp.asarray(page_ids)
            def distances(buffer):
                out = cp.empty(len(rows),"f4")
                score(((len(rows)+7)//8,1),(256,),
                      (buffer,query,order,np.int32(len(rows)),out))
                return out.get().view("u4")
            reference = distances(source)
            for mode in modes:
                driver.graphs[mode].launch(stream=cp.cuda.Stream.null)
                slots = driver.slot[device_pages]
                landed = cp.empty_like(source)
                landed.view("u1").fill(0xA7)
                driver.receive((len(page_ids),),(128,),(driver.sq,driver.bell,slots,device_pages,
                    source,landed,np.int32(len(page_ids)),np.int32(1)))
                measured = distances(landed)
                np.testing.assert_array_equal(reference,measured)
                candidates = (measured.astype("u8")<<32) | inverse[rows].astype("u8")
                top = np.unique(np.r_[keys[batch,0,lane],candidates])[:10]
                np.testing.assert_array_equal(top,keys[batch,2,lane])
                np.testing.assert_array_equal(top.astype("i4"),answers[ix])
                result.append(dict(batch=batch, lane=lane, query=ix%1024, mode=mode,
                                   candidates=len(rows), pages=len(page_ids),distance_sha256=digest(measured),
                                   top_keys=[int(k) for k in top]))
            print("verified rerank",ix%1024,len(rows),"posting entries",flush=True)
    (args.out/"scores.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
