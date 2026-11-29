# Optional observational diagnostics v1

`HAVEN_DIAGNOSTICS=1` emits one JSON record on stderr, after successful completion: EventQueue callback count, simulated elapsed picoseconds, and DeviceDriver action counts. Initialization is excluded. Default stdout is unchanged. These are simulator counters, not physical measurements or calibrated throughput. Any other set value is rejected.

Validation covers fixed-duration, batch MAC32, unbounded streaming and two-frame streaming. On/off stdout is byte-identical in all four; off stdout is also byte-identical to the prior indexed executable. Action counts conserve handoff/arrival/acceptance/response/delivery and sense issue/finish counts, and initialization writes/erases are absent. Six bounded cases, six answer pairs and 32 negatives pass unchanged. CI runs the diagnostic contract.

The independently capped 32-job/QD64 batch investigation observes 1428 handoffs, 1427 arrivals/acceptances/window releases, and only two sense issues before its 10000-event cap. Simulated time advances; this is an incomplete prefix. It supports investigating arrival/accepted-set processing costs rather than declaring the prior timeout a deadlock, but does not yet quantify total runtime causes. Complete extended-matrix validation is still running separately.

No scheduling/timing/arrival parameters changed. Paper alignment and hardware calibration remain incomplete; performance experiments remain disabled.
