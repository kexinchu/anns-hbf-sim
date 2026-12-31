"""Verify the matched replay and reduce it on a common measured GPU clock."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def load_case(root, name, inputs, reference):
    directory = root / name
    report = json.loads((directory / "summary.json").read_text())
    answer = np.load(directory / "answers.npy")
    assert report["identical_to_exact_fixed32"] == len(reference) == 640
    assert np.array_equal(np.sort(answer, axis=1), np.sort(reference, axis=1))
    assert report["batch"] == 32 and report["qd"] == 8
    assert report["gpu_raw_page_budget_bytes"] == 4 * 1024**2
    completed = defaultdict(dict)
    last = -1
    with (directory / "receipts.jsonl").open() as file:
        for line in file:
            receipt = json.loads(line)
            page, mask = receipt["page"], receipt["mask"]
            phase = completed[receipt["batch"], receipt["phase"]]
            assert page not in phase and mask in (1, 2, 3) and receipt["complete_ps"] >= last
            phase[page] = mask
            last = receipt["complete_ps"]
    assert len(report["batches"]) == len(inputs["search_ps"])
    feedback = name not in ("wave", "rolling", "bank")
    for b, batch in enumerate(report["batches"]):
        cand = inputs["ids"][b * 32:(b + 1) * 32]
        assert batch["search_ps"] == inputs["search_ps"][b]
        first, second = completed[b, 1], completed[b, 2]
        assert set(first) == set((cand[:, :16] // 2 if feedback else cand // 2).ravel())
        for column, mask_by_page in (("first", first), ("second", second)):
            assert batch[column]["requests"] == len(mask_by_page)
            assert batch[column]["bytes"] == sum(4096 if mask == 3 else 2048
                                                 for mask in mask_by_page.values())
        for vid in (cand[:, :16] if feedback else cand).ravel():
            assert first[int(vid) // 2] & (1 << (int(vid) % 2))
        for vid in cand[batch["escalated_indices"], 16:].ravel():
            page, half = divmod(int(vid), 2)
            assert (first.get(page, 0) | second.get(page, 0)) & (1 << half)
    return report, completed


def normalize(reports):
    result = []
    for report in reports:
        finish_ps, latencies = [], []
        for i, batch in enumerate(report["batches"]):
            peer_batches = [peer["batches"][i] for peer in reports]
            assert all(p["escalated_indices"] == batch["escalated_indices"] for p in peer_batches)
            gpu1, gpu2 = (int(np.median([p[field] for p in peer_batches]))
                          for field in ("gpu1_ps", "gpu2_ps"))
            first = batch["search_ps"] + batch["first"]["ps"] + gpu1 + 2
            second = first + batch["second"]["ps"] + (gpu2 + 1 if gpu2 else 0)
            retry = set(batch["escalated_indices"])
            finish_ps.append(second)
            latencies.extend(second if q in retry else first for q in range(32))
        result.append({**{k: v for k, v in report.items() if k != "batches"},
                       "matched_gpu_qps": len(latencies) * 1e12 / sum(finish_ps),
                       "matched_gpu_p99_ms": float(np.quantile(
                           latencies, .99, method="inverted_cdf") / 1e9)})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--peer", action="store_true")
    a = p.parse_args()
    inputs = np.load(a.path / "inputs.npz")
    schedules = ["wave", "rolling", "bank"]
    reads = ["full", "half", "adaptive"] + (["adaptive-peer"] if a.peer else [])
    cases = {n: load_case(a.path, n, inputs, inputs["reference"]) for n in schedules + reads}
    assert all(cases[n][1] == cases["wave"][1] for n in schedules)
    assert all(cases[n][0]["recall_at_10"] == cases["wave"][0]["recall_at_10"]
               for n in schedules + reads)
    output = dict(
        validation="all receipt coverage, the fixed-page control, and all 640 answer sets checked",
        normalization="Per cohort and phase, median over the measured CUDA service of matched arms",
        p99="nearest-rank per query under 20 serialized batch arrivals",
        fixed_candidates=normalize([cases[n][0] for n in schedules]),
        feedback=normalize([cases[n][0] for n in reads]),
        inputs=json.loads((a.path / "input-summary.json").read_text()))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
