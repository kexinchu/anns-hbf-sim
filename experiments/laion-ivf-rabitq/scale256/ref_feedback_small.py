"""Confirm small batches for the strict 30M HBF feedback run, under the shared GPU lock."""
import json
import mmap
import re
import sys
from statistics import mean

import numpy as np

from reference_strong import (
    DEST, OUT, SEEDS, Spill, forecast, group_counts, matched_trials, measured, qualifies,
)

MODE = "hbf-feedback-all"
RESULT = DEST / f"30m.{MODE}.json"
BACKUP = DEST / f"30m.{MODE}.b4.json"
CHECK = DEST / "30m.feedback-small-check.json"
LOG = DEST / f"30.{MODE}.log"
SHORT_SEED = 7017
RATES = {2: (495, 460, 420, 380, 360, 340, 320, 300, 270, 250, 200),
         1: (365, 330, 300, 260, 220, 175, 130, 90, 45)}


def save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(path)


def throughput(point):
    return mean(run["completed_qps"] for run in point["trials"]) if point else 0.


def original_record():
    if BACKUP.exists():
        return json.loads(BACKUP.read_text())
    if RESULT.exists():
        record = json.loads(RESULT.read_text())
        if "small_batch_check" not in record:
            save(BACKUP, record)
            return record
    # Older reference entry points raised on failure before saving full trials.
    # The surviving B4 log retains only rounded rates and the two overall means.
    lines = LOG.read_text() if LOG.exists() else ""
    original_attempts = []
    for rate, left, right in re.findall(
            r"30 hbf-feedback-all 4 ([0-9.]+) False \[([0-9.]+), ([0-9.]+)\]", lines):
        original_attempts.append(dict(b=4, printed_rate=float(rate), passed=False,
                                      printed_means_ms=[float(left), float(right)]))
    return dict(size=30, mode=MODE, attempts=[], best=None, screen=[], matched=[],
                b4_log=lines, b4_log_attempts=original_attempts)


def main(refine=False):
    record = original_record()
    if RESULT.exists():
        completed = json.loads(RESULT.read_text())
        if completed.get("small_batch_check") == str(CHECK):
            record["matched"] = completed["matched"]
            record["peak_gib"] = max(record.get("peak_gib", 0.), completed["peak_gib"])
    ep = Spill(30)
    ep.params = {"fixed": (480, 256)}
    ep.k = 512
    for fixture in (ep.raw, ep.ext):
        fixture._mmap.madvise(mmap.MADV_RANDOM)
    ep.freeze_short(480)
    expected = np.load(OUT / "30m.strict.answers.npy")
    expected_sets = np.sort(expected, axis=1)
    recall = float((expected[:, :, None] == ep.truth[256:, None, :]).any(1).mean())

    check = dict(nprobe=480, shortlist=512, rerank=256, test_rows=[256, 1280],
                 seed_screen=SHORT_SEED, seconds_screen=2, seeds_confirm=SEEDS,
                 seconds_confirm=8, service=[], warm_screen=[], attempts=[], recall=recall)
    if CHECK.exists():
        prior = json.loads(CHECK.read_text())
        for key in ("recall", "nprobe", "shortlist", "rerank", "test_rows"):
            assert prior[key] == check[key]
        check.update(prior)
    batches = [2] if throughput(record["best"]) >= 420 else [2, 1]
    warm = list(batches)
    if all(row["b"] != 4 for row in record["screen"]):
        warm.append(4)
    for b in warm:
        ep.request(0, b, MODE)
        if any(sample["b"] == b for sample in check["service"]):
            continue
        times = []
        for i in range(0, 1024, b):
            ms, ids, _, _ = ep.request(256+i, b, MODE)
            np.testing.assert_array_equal(np.sort(ids, axis=1), expected_sets[i:i+b])
            times.append(ms)
        entry = dict(b=b, pred=forecast(times, b), times=times,
                     id_verified_rows=1024, start_row=256)
        check["service"].append(entry)
        print("service", b, round(mean(times), 3), round(entry["pred"], 1), flush=True)
        save(CHECK, check)

    if "paired_b4" not in check:
        rng = np.random.default_rng(SHORT_SEED)
        groups = rng.permutation(256)[:64]
        pair = {"start_rows": (256+4*groups).tolist(), "b": 4, "seed": SHORT_SEED}
        modes = ("hbf-256", MODE)
        for mode in modes:
            ep.request(128, 4, mode)
            pair[mode] = dict(times=[], pages=[], media_ms=[])
        for i, group in enumerate(groups):
            offset = int(4*group)
            for mode in (modes if i % 2 == 0 else modes[::-1]):
                ms, ids, pages, media = ep.request(256+offset, 4, mode)
                np.testing.assert_array_equal(np.sort(ids, axis=1), expected_sets[offset:offset+4])
                pair[mode]["times"].append(ms)
                pair[mode]["pages"].append(int(pages + ep.code_pages))
                pair[mode]["media_ms"].append(media)
        assert pair[modes[0]]["pages"] == pair[modes[1]]["pages"]
        check["paired_b4"] = pair
        save(CHECK, check)
        print("paired b4", [(m, round(mean(pair[m]["times"]),3)) for m in modes], flush=True)

    eligible = [p for p in [record["best"], *check["attempts"]] if p and p["passed"]]
    best = max(eligible, key=throughput) if eligible else None
    for b in batches:
        if any(p["b"] == b and p["passed"] for p in check["attempts"]):
            continue
        rates = [r for r in RATES[b] if not best or r > best["rate"]]
        # A B4 or B2 winner can sit above the fastest plausible small batch.
        # Retain an independent check for every batch selected at startup.
        if not rates:
            rates = [RATES[b][0]]
        for index, rate in enumerate(rates):
            if any(p["b"] == b and p["rate"] == rate for p in check["attempts"]):
                continue
            previous = next((p for p in check["warm_screen"] if p["b"] == b and p["rate"] == rate), None)
            if previous:
                short_ok = previous["passed"]
            else:
                short = measured(ep, MODE, b, rate, SHORT_SEED, 2.)
                short_ok = bool(qualifies(short, rate))
                check["warm_screen"].append(dict(b=b, rate=rate, passed=short_ok, trial=short))
                save(CHECK, check)
                print("screen", b, rate, short_ok, round(short["lat_ms"], 2), flush=True)
            if not short_ok and index < len(rates)-1:
                continue
            trials = [measured(ep, MODE, b, rate, seed, 8.) for seed in SEEDS]
            passed = all(qualifies(t, rate) for t in trials)
            point = dict(b=b, rate=rate, passed=passed, trials=trials)
            check["attempts"].append(point)
            save(CHECK, check)
            print("confirm", b, rate, passed, [round(t["lat_ms"], 2) for t in trials],
                  round(throughput(point), 2), flush=True)
            if passed:
                if throughput(point) > throughput(best):
                    best = point
                break

    if refine:
        # The short B2 screen can be cold after the index is reloaded. Check
        # the two neighboring rates on the steady-state endpoint with both seeds.
        b = 2
        for offset in range(0, 1024, b):
            _, ids, _, _ = ep.request(256+offset, b, MODE)
            np.testing.assert_array_equal(np.sort(ids, axis=1), expected_sets[offset:offset+b])
        for rate in (380, 360):
            if any(p["b"] == b and p["rate"] == rate for p in check["attempts"]):
                continue
            trials = [measured(ep, MODE, b, rate, seed, 8.) for seed in SEEDS]
            passed = all(qualifies(t, rate) for t in trials)
            point = dict(b=b, rate=rate, passed=passed, trials=trials,
                         warmup_queries=1024, phase="warm confirmation")
            check["attempts"].append(point)
            save(CHECK, check)
            print("warm confirmation", b, rate, passed, [round(t["lat_ms"], 2) for t in trials],
                  round(throughput(point), 2), flush=True)
            if passed and throughput(point) > throughput(best):
                best = point
                break

    if not record["matched"] or not record["matched"][0].get("media_idles_paced"):
        with np.load(OUT / "30m.p480.k512.final.npz") as candidates:
            labels = candidates["ids"][256:]
        short = np.load(OUT / "30m.p480.k512.short.npy")[256:]
        counts = group_counts(labels, short, 1)
        record["matched"] = matched_trials(ep, MODE, counts[:, :2].sum(1)*4096)
    ep.memory()
    record["attempts"].extend(check["attempts"])
    record["screen"] = [s for s in record["screen"] if s["b"] not in warm] + check["service"]
    record.update(small_batch_check=str(CHECK), best=best, batch=best["b"] if best else None,
                  recall=recall, peak_gib=max(record.get("peak_gib", 0.), ep.peak/2**30))
    save(RESULT, record)
    print("result", best, "matched", record["matched"], flush=True)


if __name__ == "__main__":
    main(refine="--refine" in sys.argv[1:])
