"""Replay the two dependent W1 IVF demand waves with paired live software clocks."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONTROLLER = ROOT / "experiments/laion-ivf-rabitq/scale256/stream30"
sys.path.insert(0, str(CONTROLLER))
import media

TICKS_US = media.TICKS_MS // 1000
SENSE = 20 * TICKS_US
QD = 20_000
CHANNELS = 16
COLD_BASE = 7_500_000
ROWS = 30_000_000
HOT = 6_500_000
PAGE = 4096
# refine.cu takes 64 sign bytes, 384 magnitude bytes, two f32s and one i32.
CODE_DATA = 460
POLICIES = {"host", "native_host", "device", "device_span"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=4096)
def controller_full(packed):
    """Original IVF controller, an isolated wave with no software time."""
    ids = np.frombuffer(packed, dtype="<i4")
    if not len(ids):
        return 0
    trace = media.prepare([[0.]], [[None]], [[ids]])
    result = media.isolate(trace, prefetch=False)
    _, _, stats = trace.single[False, 2**30]
    stats = stats[0]
    require(result["no_tail"] and stats.returns == len(ids) and stats.max_out == len(ids),
            "original controller completion count / QD mismatch")
    ticks = int(np.rint(result["service_ms"][0] * media.TICKS_MS))
    require(stats.gpu == stats.overlap == 0 and stats.media == ticks, "W1 media accounting")
    return ticks


def variable_wave(pages, returned):
    """Exact variable-width extension only for a single wave fitting all credits.

    All requests issue together at relative tick zero. The kth issue to a unit
    completes sense at k*SENSE. The C++ controller sends each ready page on its
    channel in (ready tick, issue sequence) order. For one such FIFO, the final
    tick is max_i(sense_ready[i] + transfer_duration[i:].sum()).
    """
    n = len(pages)
    require(n == len(returned) and n <= QD, "wave exceeds available credits")
    if n == 0:
        return 0
    require(np.all((returned > 0) & (returned <= PAGE) & (returned % 64 == 0)),
            "invalid transfer length")
    units = pages % QD
    order = np.argsort(units, kind="stable")
    index = np.arange(n, dtype=np.int64)
    start = np.r_[True, np.diff(units[order]) != 0]
    depth = index - np.maximum.accumulate(np.where(start, index, 0)) + 1
    ready = np.empty(n, dtype=np.int64)
    ready[order] = depth * SENSE
    channel = pages % CHANNELS
    order = np.lexsort((index, ready, channel))
    first = np.r_[0, np.flatnonzero(np.diff(channel[order]))+1]
    # 192 GB/s per channel = 64 bytes per tick.
    transfer = returned[order] // 64
    ends = np.cumsum(transfer)
    prefix = ends - transfer
    tail = ends[np.r_[first[1:]-1, n-1]]
    return int(np.max(np.maximum.reduceat(ready[order]-prefix, first) + tail))


def mask_ledger(pages, masks, kind, span):
    row = 512 if kind == "code" else 1024
    lanes = PAGE // row
    lower, upper = ((COLD_BASE+HOT//8, COLD_BASE+ROWS//8) if kind == "code"
                    else (0, COLD_BASE))
    require(np.all((pages >= lower) & (pages < upper)) and len(pages) == len(np.unique(pages)),
            "invalid or repeated " + kind + " page")
    m = np.asarray(masks, dtype=np.int64)
    require(len(m) == len(pages) and np.all((m > 0) & (m < (1 << lanes))),
            "invalid " + kind + " row mask")
    # Table indexes include only 0..255. Mask holes count as transmitted, not useful.
    pop, width = mask_tables()
    transferred = width[m]*row if span else np.full(len(m), PAGE, dtype=np.int64)
    return transferred, int(pop[m].sum()) * row


@lru_cache(maxsize=1)
def mask_tables():
    values = range(256)
    return (np.array([i.bit_count() for i in values], dtype=np.int64),
            np.array([i.bit_length()-(i & -i).bit_length()+1 if i else 0 for i in values],
                     dtype=np.int64))


def stages(row):
    # Event intervals use one stream. The measured wall residual includes host
    # result delivery and any time outside the timed event sequence.
    times = [float(row["scan_us"]) + float(row["plan_code_us"]),
             float(row["refine_us"]) + float(row["plan_raw_us"]),
             float(row["rank_us"]) + float(row["wall_tail_us"])]
    require(np.isfinite(times).all() and min(times) >= 0, "invalid software interval")
    require(np.isclose(sum(times), float(row["sw_us"]), rtol=1e-10, atol=1e-5),
            "software intervals do not conserve paired wall time")
    return np.rint(np.array(times) * TICKS_US).astype(np.int64)


def read_archives(raw, inputs):
    with np.load(raw/"pages.npz", allow_pickle=False) as f:
        traces = {}
        for kind in ("code", "raw"):
            pages, masks, offsets = (f[kind+"_"+k] for k in ("pages", "masks", "offsets"))
            require(pages.dtype == np.dtype("<i4") and masks.dtype == np.uint8 and
                    offsets.dtype == np.dtype("<i8") and offsets.shape == (len(inputs)+1,) and
                    pages.shape == masks.shape == (offsets[-1],) and offsets[0] == 0 and
                    (np.diff(offsets) >= 0).all(), "invalid packed trace array " + kind)
            traces[kind] = pages, masks, offsets
    return traces


def replay(raw, passes, batches):
    with (raw/"batches.csv").open() as f:
        inputs = list(csv.DictReader(f))
    meta = json.loads((raw/"summary.json").read_text())
    require(meta["passes"] == passes and meta["queries_per_pass"] == 4*batches and
            meta["short"] == 512 and meta["final"] == 256 and meta["probe"] == 350 and
            meta["shared_scan"] is True, "workload differs from requested IVF workload")
    policies = {r["policy"] for r in inputs}
    require({"host", "device"} <= policies <= POLICIES, "invalid policies")
    indices = {int(r["trace_index"]) for r in inputs}
    require(indices == set(range(len(inputs))) and len(inputs) == passes*batches*len(policies),
            "missing or repeated batch trace")
    traces = read_archives(raw, inputs)
    records, paired = [], {}
    seen = set()
    for row in inputs:
        ti, p, b = map(int, (row["trace_index"],row["pass"],row["batch"]))
        policy, nq, hits = row["policy"], int(row["nq"]), int(row["correct_hits"])
        require(0 <= p < passes and 0 <= b < batches and nq == 4 and
                int(row["query_start"]) == 256+b*nq and 0 <= hits <= 10*nq and
                (p,b,policy) not in seen, "invalid pass, batch or result")
        seen.add((p,b,policy))
        ticks = stages(row)
        info = dict(policy=policy, **{"pass":p}, batch=b, query_start=int(row["query_start"]),
                    trace_index=ti, nq=nq, correct_hits=hits, peak_device_bytes=int(row["peak_bytes"]),
                    before_code_ticks=int(ticks[0]),between_waves_ticks=int(ticks[1]),
                    after_raw_ticks=int(ticks[2]),software_ticks=int(ticks.sum()))
        identity = [hits, row["short_hash"],row["candidates_hash"],row["scores_hash"],row["top10_hash"],
                    float(row["scan_us"])]
        for kind,limit in (("code",nq*512),("raw",nq*256)):
            all_pages, all_masks, offsets = traces[kind]
            lo, hi = offsets[ti:ti+2]
            pages, masks = all_pages[lo:hi],all_masks[lo:hi]
            require(len(pages) <= limit, "too many pages for candidate count")
            require(kind != "raw" or len(pages) > 0, "empty raw-vector stage")
            returned, useful = mask_ledger(pages,masks,kind,policy=="device_span")
            full = np.full(len(pages), PAGE, dtype=np.int64)
            reference = controller_full(pages.tobytes())
            require(variable_wave(pages,full) == reference, "variable clock disagrees with original IVF controller")
            media_ticks = variable_wave(pages,returned) if policy=="device_span" else reference
            require(media_ticks <= reference and useful == int(row[kind+"_useful_bytes"]) and
                    returned.sum() == int(row[kind+"_transferred_bytes"]), "invalid payload ledger")
            key = np.argsort(pages)
            identity.append(hashlib.sha256(pages[key].tobytes()+masks[key].tobytes()).digest())
            info.update({kind+"_ticks":media_ticks,kind+"_full_ticks":reference,
                         kind+"_pages":len(pages),kind+"_useful_bytes":useful,
                         kind+"_returned_bytes":int(returned.sum())})
        require(identity == paired.setdefault((p,b),identity), "policies do not share workload / scores")
        active = info["code_ticks"]+info["raw_ticks"]
        sensed = info["code_pages"]+info["raw_pages"]
        useful = info["code_useful_bytes"]+info["raw_useful_bytes"]
        info.update(service_ticks=info["software_ticks"]+active, active_ticks=active,
                    peak_qd=max(info["code_pages"],info["raw_pages"]), sense_reads=sensed,
                    sense_bytes=PAGE*sensed, useful_bytes=useful,
                    decoder_used_bytes=info["code_useful_bytes"]//512*CODE_DATA+info["raw_useful_bytes"],
                    returned_bytes=info["code_returned_bytes"]+info["raw_returned_bytes"])
        records.append(info)
    return records


def aggregate(policy, rep, rows):
    nq = sum(r["nq"] for r in rows)
    wall = sum(r["service_ticks"] for r in rows)
    active = sum(r["active_ticks"] for r in rows)
    useful, returned, decoded, sensed = [sum(r[k] for r in rows)
        for k in ("useful_bytes","returned_bytes","decoder_used_bytes","sense_bytes")]
    qps = nq * media.TICKS_MS*1000 / wall
    return dict(policy=policy, **{"pass":rep}, queries=nq,batches=len(rows),
                service_ms=wall/media.TICKS_MS,qps=qps,
                mean_ms=wall/media.TICKS_MS/len(rows),
                p99_ms=float(np.percentile([r["service_ticks"] for r in rows],99))/media.TICKS_MS,
                recall10=sum(r["correct_hits"] for r in rows)/(10*nq),
                code_ms=sum(r["code_ticks"] for r in rows)/media.TICKS_MS,
                raw_ms=sum(r["raw_ticks"] for r in rows)/media.TICKS_MS,
                software_ms=(wall-active)/media.TICKS_MS,active_ms=active/media.TICKS_MS,
                inflight_pct=100*active/wall,peak_qd=max(r["peak_qd"] for r in rows),
                sensed_bytes=sensed,returned_bytes=returned,useful_record_bytes=useful,
                decoder_used_bytes=decoded,useful_e2e_GBs=useful*3/wall,
                useful_active_GBs=useful*3/active,return_e2e_GBs=returned*3/wall,
                decoder_e2e_GBs=decoded*3/wall, sensing_traffic_GBs=sensed*3/wall,
                peak_device_GiB=max(r["peak_device_bytes"] for r in rows)/(1<<30))


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["policy"]][r["pass"],r["batch"]] = r
    summary, pairs = [], []
    passes = sorted({r["pass"] for r in rows})
    for name, series in sorted(groups.items()):
        for rep in [*passes, "all"]:
            subset = [r for (p,_),r in series.items() if p==rep or rep=="all"]
            summary.append(aggregate(name,rep,subset))
    comparisons = [("host","native_host"),("host","device"),("native_host","device"),
                   ("device","device_span"),("native_host","device_span")]
    for base, mode in comparisons:
        if base not in groups or mode not in groups:
            continue
        for rep in [*passes,"all"]:
            keys=[k for k in sorted(groups[base]) if k[0]==rep or rep=="all"]
            a,b = (np.array([groups[pol][k]["service_ticks"] for k in keys],np.int64)
                   for pol in (base,mode))
            delta_us=(a-b)/TICKS_US
            pairs.append(dict(baseline=base,policy=mode, **{"pass":rep},batches=len(keys),
                paired_qps_gain_pct=100*(a.sum()/b.sum()-1),
                paired_mean_latency_saving_us=float(delta_us.mean()),
                paired_median_latency_saving_us=float(np.median(delta_us)),
                min_latency_saving_us=float(delta_us.min()),wins=int((a>b).sum())))
    return summary,pairs


def selftest():
    empty = np.array([],dtype="i4")
    require(variable_wave(empty, empty) == controller_full(b"") == 0, "no work")
    cases = [
        ([0],[4096],60064), ([0,1],[4096,4096],60064),
        ([0,16],[4096,4096],60128), ([0,20_000],[4096,4096],120064),
        ([0,16],[1024,512],60024), ([0,20_000,16],[1024,512,4096],120008)]
    for pages,lengths,expected in cases:
        ids = np.array(pages,"<i4")
        require(variable_wave(ids,np.array(lengths)) == expected, "bad bank/channel clock")
        full = np.full(len(ids),4096, dtype=np.int64)
        require(variable_wave(ids,full) == controller_full(ids.tobytes()), "diverged full clock")
    sizes,useful = mask_ledger(np.array([0,1]), np.array([0b1001,0b0100]),"raw",True)
    require(sizes.tolist() == [4096,1024] and useful==3072, "span did not include interior hole")
    print("PASS empty wave, independent channels, shared channel, shared unit, range returns, mask holes")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",nargs="?",type=Path,help="live.py raw directory")
    ap.add_argument("output",nargs="?",type=Path,help="new CSV files under this directory")
    ap.add_argument("--expected-batches",type=int,default=256,help="per pass")
    ap.add_argument("--expected-passes",type=int,default=2)
    ap.add_argument("--self-test",action="store_true")
    a = ap.parse_args()
    if a.self_test:
        selftest()
        return
    if not a.raw or not a.output or min(a.expected_batches,a.expected_passes)<1:
        ap.error("specify input and output directories with positive sizes")
    rows = replay(a.raw,a.expected_passes,a.expected_batches)
    summary,pairs = summarize(rows)
    a.output.mkdir(parents=True,exist_ok=True)
    names=("replay_batches.csv","summary.csv","pairs.csv","replay_manifest.json")
    require(not any((a.output/name).exists() for name in names),"refusing to overwrite recorded outputs")
    for name,data in zip(names,(rows,summary,pairs)):
        write_csv(a.output/name,data)
    src=[CONTROLLER/"media.py",CONTROLLER/"media.cpp",Path(__file__).resolve(),media.BUILD/"physical.so"]
    cfg=dict(window=1,batch=4,channels=CHANNELS,units=QD,page_qd=QD,page_bytes=PAGE,
             tick_ns="1/3",sense_us=20,physical_GBs_per_channel=192,
             cold_record_bytes=512,raw_record_bytes=1024,cold_scored_bytes=CODE_DATA,
             useful="distinct requested record slots per wave, including long-code record padding",
             latency="single synchronous batch; admission to ordered answers, no external queuing or batch fill",
             full="existing stream30/media.isolate; independently compared every wave to variable-length formula",
             span="one full page sense then one contiguous min..max row range on existing channel",
             sha256={str(f):sha(f) for f in src+[a.raw/"batches.csv",a.raw/"pages.npz",a.raw/"summary.json"]})
    (a.output/names[-1]).write_text(json.dumps(cfg,indent=2)+"\n")
    for r in summary:
        if r["pass"] == "all":
            print(f"{r['policy']}: {r['qps']:.2f} QPS, {r['useful_e2e_GBs']:.4f} useful GB/s, "
                  f"{r['inflight_pct']:.3f}% in flight; recall@10 {r['recall10']:.5f}")


if __name__ == "__main__":
    main()
