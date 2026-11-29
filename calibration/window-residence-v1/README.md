# Exact residence diagnostic

Reanalysis of immutable random-window-v2 indexed traces; not a new simulation,
not complete CHECK validation and not external calibration. No fitting performed.

Independent interval clipping, completion-cohort boundary conservation, and a
separate event-delta sweep agree for all 32 windows. Qbar is exactly 128 in each.
Thus internal-window drift here is not caused by falling parent occupancy. This
accounting does not identify the causal cache/queue mechanism.

The payload-v3/4096 third/fourth time intervals contain 3073/3071 completions due
to a timestamp tie. Frozen rank windows still contain 3072 each: throughput and
5% acceptance are unchanged. Conservation uses ALL completions in (a,b], whereas
rank-normalized residence cost uses the frozen count. It is not cohort latency.
The first implementation rejected tied boundaries and failed on this actual trace;
that unsupported restriction was removed and a hand-derived tied example added.

Tests: hand-derived boundary and tied examples, 8 invalid-input cases, 32 archived
clipping/sweep differentials; existing long-window and build-diff contracts rerun.
No production simulation behavior changed. Full 4KiB CHECK run remains separate
and live at archive creation. performance_ready/hardware_calibrated remain false.
