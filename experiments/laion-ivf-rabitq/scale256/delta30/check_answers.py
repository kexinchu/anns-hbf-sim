"""Audit the unconstrained endpoints, checking boundary ties and a CPU exact rerank."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = Path("build/delta30/check")
DATA = Path("build/laion-ivf/scale/data")
STRICT = Path("build/laion-ivf/strict256")
HOST = Path("build/stream30/host")
ARMS = ("native", "delta")


def membership(a, b):
    return np.all(np.sort(a, axis=1) == np.sort(b, axis=1), axis=1)


def hits(top, truth):
    return (top[:, :, None] == truth[:, None, :]).any(1).sum(1)


def raw_reader():
    ids = np.load(HOST / "raw.ids.npy", mmap_mode="r")
    packed = np.load(HOST / "raw.data.npy", mmap_mode="r")
    corpus = np.memmap(DATA / "30m.f16", dtype="f2", mode="r", shape=(30_000_000, 512))
    def read(vectors):
        pos = np.minimum(np.searchsorted(ids, vectors // 4), len(ids)-1)
        known = ids[pos] == vectors // 4
        data = np.empty((len(vectors), 512), dtype="f4")
        data[known] = packed[pos[known], vectors[known] % 4]
        data[~known] = corpus[vectors[~known]]
        return data
    return read


def raw_scorer():
    src, so = HERE / "check_exact.cpp", BUILD / "exact.so"
    if not so.exists() or src.stat().st_mtime_ns > so.stat().st_mtime_ns:
        subprocess.run(["c++", "-O3", "-march=native", "-fno-fast-math", "-std=c++17",
                        "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    score = C.CDLL(str(so.resolve())).score_raw
    score.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
    score.restype = None
    read = raw_reader()
    def rerank(ids, q):
        scores = np.empty(len(ids), dtype="f4")
        vec = read(ids)
        query = np.ascontiguousarray(q, dtype="f4")
        score(vec.ctypes.data, query.ctypes.data, len(ids), scores.ctypes.data)
        return scores
    return rerank


def audit(inputs):
    ref_short = np.load(STRICT / "30m.p480.k512.short.npy", mmap_mode="r")
    with np.load(STRICT / "30m.p480.k512.final.npz") as reference:
        ref_long = reference["ids"]
    with np.load(inputs) as data:
        rec = dict(data)
    query_ids = rec["qid"]
    assert np.array_equal(query_ids, np.arange(256, 1280))
    truth = np.load(DATA / "30m.gt.npy")[query_ids]
    qvec = np.load("build/laion-ivf/graph-v1/query.npy", mmap_mode="r")[query_ids-256]
    ref_top = np.load(STRICT / "30m.strict.answers.npy")[query_ids-256]
    report = {"queries": len(query_ids), "archive_recall_at_10": float(hits(ref_top, truth).mean()/10)}
    rerank = raw_scorer()
    short, long, top = {}, {}, {}
    ss, ls = {}, {}
    for arm in ARMS:
        short[arm], long[arm], top[arm] = (rec[f"{arm}_{name}"] for name in
                                            ("short_ids", "long_ids", "top10"))
        ss[arm], ls[arm] = rec[f"{arm}_short_scores"], rec[f"{arm}_long_scores"]
        for k, ids in ((512, short[arm]), (256, long[arm]), (10, top[arm])):
            assert ids.shape == (len(query_ids), k) and ids.dtype.kind in "iu"
            assert np.all((ids >= 0) & (ids < 30_000_000))
            assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        assert ss[arm].shape == short[arm].shape and ls[arm].shape == long[arm].shape
        assert np.isfinite(ss[arm]).all() and np.isfinite(ls[arm]).all()
        for row in range(len(query_ids)):
            assert np.isin(long[arm][row], short[arm][row]).all()
            d = rerank(long[arm][row], qvec[row])
            order = np.argsort(long[arm][row])
            pos = order[np.searchsorted(long[arm][row, order], top[arm][row])]
            np.testing.assert_array_equal(long[arm][row, pos], top[arm][row])
            # Regardless of chosen tied IDs and their order, the returned
            # distances must equal the ten smallest exact distances **in order**.
            np.testing.assert_array_equal(d[pos], np.sort(d)[:10], err_msg=f"{arm} query {query_ids[row]}")
        score = hits(top[arm], truth)
        report[arm] = dict(recall_at_10=float(score.mean()/10), exact_cpu_rerank_rows=len(score),
                           archive_short_set_equal=int(membership(short[arm], ref_short[query_ids]).sum()),
                           archive_long_set_equal=int(membership(long[arm], ref_long[query_ids]).sum()),
                           archive_top10_set_equal=int(membership(top[arm], ref_top).sum()))
    bad_short = np.flatnonzero(~membership(short["native"], short["delta"]))
    bad_long = np.flatnonzero(~membership(long["native"], long["delta"]))
    bad_top = np.flatnonzero(~membership(top["native"], top["delta"]))
    for row in range(len(query_ids)):
        for sets, scores in ((short, ss), (long, ls)):
            shared, a, b = np.intersect1d(sets["native"][row], sets["delta"][row],
                                          assume_unique=True, return_indices=True)
            np.testing.assert_array_equal(scores["native"][row, a], scores["delta"][row, b],
                                          err_msg=f"score mismatch for query {query_ids[row]}")
            assert len(shared) == len(a)
    for row in bad_short:
        for arm, other in (ARMS, ARMS[::-1]):
            exclusive = ~np.isin(short[arm][row], short[other][row])
            assert np.all(ss[arm][row, exclusive] == ss[other][row].max() ), (query_ids[row], arm)
        assert ss["native"][row].max() == ss["delta"][row].max()
    for row in bad_long:
        for arm, other in (ARMS, ARMS[::-1]):
            exclusive = ~np.isin(long[arm][row], long[other][row])
            shared_input = np.isin(long[arm][row], short[other][row])
            assert np.all(ls[arm][row, exclusive & shared_input] >= ls[other][row].max()), (query_ids[row],arm)
    report["unforced_native_vs_delta"] = dict(
        short_set_equal=len(query_ids)-len(bad_short), short_cutoff_tie_qids=query_ids[bad_short].tolist(),
        long_set_equal=len(query_ids)-len(bad_long), long_set_changed_qids=query_ids[bad_long].tolist(),
        long_ties_with_identical_shortlist_qids=query_ids[np.setdiff1d(bad_long,bad_short)].tolist(),
        top10_order_equal=int(np.all(top["native"]==top["delta"],axis=1).sum()),
        top10_set_equal=len(query_ids)-len(bad_top), top10_set_changed_qids=query_ids[bad_top].tolist(),
        per_query_recall_changed_qids=query_ids[hits(top["native"],truth)!=hits(top["delta"],truth)].tolist())
    details=[]
    for i in np.flatnonzero(hits(top["native"],truth)!=hits(top["delta"],truth)):
        item=dict(qid=int(query_ids[i]), long_candidate_set_equal=bool(i not in bad_long))
        for arm,other in (ARMS,ARMS[::-1]):
            ids=np.setdiff1d(top[arm][i],top[other][i])
            d=rerank(ids,qvec[i])
            item[arm]=[dict(id=int(pid),exact_squared_l2=float(distance),in_ground_truth=bool(pid in truth[i]))
                       for pid,distance in zip(ids,d)]
        details.append(item)
    report["unforced_native_vs_delta"]["per_query_recall_change_details"]=details
    if "hint_pid" in rec:
        pid, page, score, qid, ticket = (rec["hint_"+k] for k in ("pid","page","score","qid","ticket"))
        g = float(rec["hint_gate"])
        calibration=np.load("build/laion-ivf/data/query.npy",mmap_mode="r")[128:384]
        fingerprints=lambda arr: {hashlib.sha256(row.tobytes()).digest() for row in arr}
        assert not fingerprints(calibration).intersection(fingerprints(qvec))
        assert all(x.ndim==1 and x.shape==pid.shape for x in (pid, page, score, qid, ticket))
        assert np.all((6_500_000<=pid)&(pid<30_000_000)) and np.all(score < g)
        assert np.all((0<=ticket)&(ticket<512)) and np.isin(qid,query_ids).all()
        assert len(np.unique(qid.astype("i8")*512+ticket))==len(pid)
        np.testing.assert_array_equal(page,7_500_000+pid//8)
        batch=(qid.astype("i8")-256)//4
        assert len(np.unique(batch*12_000_000+page))==len(pid)
        shared_scores=0
        certifiable=(ss["delta"].max(axis=1)>=g)
        oracle_pages=0
        for row,q in enumerate(query_ids):
            emitted=pid[qid==q]
            retained,e,s=np.intersect1d(emitted,short["delta"][row],return_indices=True)
            np.testing.assert_array_equal(score[qid==q][e],ss["delta"][row,s])
            shared_scores+=len(retained)
            # All strict-gate qualifiers appear in the full scan's 512 results
            # when its 512th score is >= gate. Every eligible cold page must then
            # have reached the batch ring, even if another query published it first.
            if certifiable[row]:
                assert len(retained)==len(emitted)
                selected=short["delta"][row]
                eligible=(ss["delta"][row]<g) & (selected>=6_500_000)
                expected=np.unique(7_500_000+selected[eligible]//8)
                assert np.isin(expected,page[batch==row//4]).all()
                oracle_pages+=len(expected)
        for group in np.flatnonzero(certifiable.reshape(-1,4).all(1)):
            ix=slice(group*4,(group+1)*4)
            eligible=(ss["delta"][ix]<g) & (short["delta"][ix]>=6_500_000)
            expected=np.unique(7_500_000+short["delta"][ix][eligible]//8)
            np.testing.assert_array_equal(expected,np.sort(page[batch==group]))
        report["device_events"] = dict(count=len(pid), independently_checked_scores_on_retained_ids=shared_scores,
                                       only_cold_pages=True, distinct_per_batch=True, threshold=g,
                                       calibration_eval_query_hash_overlap=0,
                                       independently_certifiable_query_count=int(certifiable.sum()),
                                       certified_required_hint_pages_before_batch_coalescing=oracle_pages,
                                       complete_independent_page_oracle_batches=int(certifiable.reshape(-1,4).all(1).sum()))
    report["input_sha256"] = hashlib.sha256(inputs.read_bytes()).hexdigest()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, nargs="?", default=Path("build/delta30/online/unforced.npz"))
    parser.add_argument("--output", type=Path, default=BUILD/"unforced.json")
    args=parser.parse_args()
    BUILD.mkdir(exist_ok=True, parents=True)
    text=json.dumps(audit(args.input),indent=2)+"\n"
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(text)
    print(text,end="")
