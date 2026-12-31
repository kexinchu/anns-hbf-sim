"""Check incremental cold-page publication and exposed gate waits in the real scheduler."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream30"))
import media
from media_check import check as check_snapshot


def serve(timing, hints, demand, incremental=True, per_group=True):
    trace = media.prepare([timing], [hints], [demand], incremental=incremental)
    return media.run(trace, [[0.]], [0], 1, trim=0., per_group=per_group)


def main():
    cold = media.COLD
    tick = 1 / media.TICKS_MS
    transfer = 64 * tick
    sense = .02
    # Two useful hints: one has returned when required, the other is in flight.
    # A is published repeatedly and D is replaced; both must incur just one sense.
    a, b, c, d = cold + np.arange(4)
    gpu = [.01, .03, .001, .01, .05]
    hints = [[a, d], [a, b], [], None, None]
    needed = [[], [], [a, b, c], [1, 2], []]
    out = serve(gpu, hints, needed)
    grp = out["groups"]
    assert out["cold_spec_issued"] == 3 and out["cold_spec_waste"] == 1
    assert out["cold_need_cached"] == out["cold_need_inflight"] == out["cold_need_miss"] == 1
    assert out["cold_demand_issued"] == 1 and out["raw_demand_issued"] == 2
    assert out["raw_spec_issued"] == 0 and out["physical_return_pages"] == 6
    np.testing.assert_allclose(grp["cold_stall_ms"], sense + transfer, atol=tick)
    np.testing.assert_allclose(grp["raw_stall_ms"], sense + transfer, atol=tick)
    np.testing.assert_allclose(out["done_ms"], sum(gpu) + 2 * (sense + transfer), atol=tick)
    for name in ("cold", "raw"):
        for metric in media.COUNTERS:
            key = name + "_" + metric
            assert out[key] == grp[key].sum()
    for key, value in serve(gpu, hints, needed, per_group=False).items():
        np.testing.assert_allclose(value, out[key])

    # The last 50 hints are blocked by QD at the publication of B. An empty/new
    # delta preserves them; interpreting the delta as a snapshot would cancel them.
    first = np.arange(cold, cold + 20_050, dtype="i4")
    second = np.array([cold + 30_000], dtype="i4")
    gpu = [.01, .001, .001, .22, .001]
    demand = [None, None, None, [int(first[-1])], None]
    hints = [first, second, [], None, None]
    delta = serve(gpu, hints, demand)
    cumulative = serve(gpu, [first, np.r_[first, second], None, None, None], demand,
                       incremental=False)
    for key in ("cold_spec_issued", "cold_spec_waste", "cold_need_cached", "physical_return_pages",
                "cold_queued_cancelled", "outstanding_max", "done_ms", "tier_GBps"):
        np.testing.assert_array_equal(delta[key], cumulative[key])
    assert delta["outstanding_max"] == 20_000 and delta["cold_spec_issued"] == 20_051
    assert delta["cold_spec_waste"] == 20_050 and delta["cold_demand_issued"] == 0
    replaced = serve(gpu, hints, demand, incremental=False)
    assert replaced["cold_queued_cancelled"] == 51 and replaced["cold_demand_issued"] == 1

    # A dead hint on the same bank as the *next* group's raw demand delays that gate.
    # Accounting must assign the stall to the blocked request and waste to its issuer.
    # ColdBase is channel-aligned, but not unit-aligned. Use explicit colliding pages.
    target = (cold + 5) % 20_000
    trace = media.prepare([[.001, .001], [.001, .001]], [[[cold + 5], None], [None, None]],
                          [[None, None], [[target], None]], incremental=True)
    shared = media.run(trace, [[0.], [.003]], [0, 1], 1, trim=0., per_group=True)
    np.testing.assert_array_equal(shared["groups"]["cold_spec_waste"], [1, 0])
    np.testing.assert_allclose(shared["groups"]["raw_stall_ms"], [0., .037 + transfer], atol=tick)
    assert shared["done_ms"][0] < shared["drain_ms"][0]
    result = dict(delta_cold_gate_ms=out["groups"]["cold_stall_ms"].item(),
                  synthetic_credits_peak=delta["outstanding_max"],
                  incremental_issued=delta["cold_spec_issued"],
                  snapshot_on_delta_cancellations=replaced["cold_queued_cancelled"],
                  snapshot_equivalent_with_union=True, returned_or_merged_duplicate_senses=0,
                  cross_group_tail_charged=True, legacy_snapshot_regressions=check_snapshot())
    directory = Path("build/delta30/check")
    directory.mkdir(exist_ok=True, parents=True)
    report = json.dumps(result, indent=2) + "\n"
    (directory / "media.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
