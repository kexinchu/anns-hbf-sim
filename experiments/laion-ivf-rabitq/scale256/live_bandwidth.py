"""Batch-one, open-arrival check with a fixed offered rate in request bytes/s."""
from time import perf_counter_ns, sleep

import numpy as np


def matched_trials(ep, mode, bytes_per_query, target=80e6):
    """Preserve relative Poisson gaps and normalize the retained arrival span."""
    bytes_per_query = np.asarray(bytes_per_query)
    assert bytes_per_query.shape == (1024,) and bytes_per_query.min() > 0
    sample_count = max(512, round(8 * target / bytes_per_query.mean()))
    trim = sample_count // 5
    simulated = mode.startswith("hbf")
    out = []
    for seed in (12933, 84519):
        rng = np.random.default_rng(seed)
        stamps = rng.exponential(size=sample_count).cumsum()
        rows = rng.integers(0, 1024, sample_count)
        requested = int(bytes_per_query[rows[trim:]].sum())
        span_ms = requested * 1000 / target
        stamps *= span_ms / (stamps[-1] - stamps[trim - 1])
        ep.request(128, 1, mode)
        base = perf_counter_ns()
        done = 0.
        delays = []
        for i, (arrival, row) in enumerate(zip(stamps, rows)):
            if simulated:
                begin = max(done, arrival)
                if arrival > done:
                    # Let the real GPU idle for the modeled gap, as in the two
                    # physical tiers. Fixture transfer time is still replaced.
                    sleep((arrival-done)/1000)
            else:
                left = arrival - (perf_counter_ns()-base)/1e6
                if left > .12:
                    sleep((left-.06)/1000)
                while (perf_counter_ns()-base)/1e6 < arrival:
                    pass
            ms, _, pages, _ = ep.request(256+row, 1, mode)
            if simulated:
                done = begin + ms
                assert (pages + getattr(ep, "code_pages", 0))*4096 == bytes_per_query[row]
            else:
                done = (perf_counter_ns()-base)/1e6
            if i >= trim:
                delays.append(done-arrival)
        duration = done - stamps[trim-1]
        out.append(dict(seed=seed, lat_ms=float(np.mean(delays)), completed_qps=len(delays)*1000/duration,
                        path_gbs=requested/(1e6*duration), retained_bytes=requested, elapsed_ms=duration, media_idles_paced=simulated))
    return out
