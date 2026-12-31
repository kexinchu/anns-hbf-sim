"""At fixed useful-hit count, isolate the value of targeting the most congested banks."""
from pathlib import Path

import numpy as np

from oracle import assign_slots, pad_to_budget
from replay import OUT, SOURCE, SEEDS, demand, publish, read_capture


def main():
    cold = demand().cold
    for seed in SEEDS:
        rows, arrivals, records, _ = read_capture(SOURCE/f"pair.b4.r750.s{seed}.8s.npz")
        rng = np.random.default_rng(np.random.SeedSequence([seed, 223091]))
        selection = []
        for row, (phase, old, stamps, _) in zip(rows, records, strict=True):
            pages = cold[row]
            # All demanded cold pages are equally eligible, regardless of bank.
            ranked = rng.permutation(pages)[:len(old)]
            ranked = pad_to_budget(ranked, pages, old)
            assert len(np.unique(ranked)) == len(old)
            addresses, times = assign_slots(ranked, stamps)
            selection.append((phase, addresses, times, 0))
        publish(OUT/"truth_control", "uniform_truth", 750, seed, rows, arrivals, records, selection)


if __name__ == "__main__":
    main()
