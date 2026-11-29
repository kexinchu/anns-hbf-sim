# Runtime phase attribution (partial traces)

Existing EventLab RuntimeProfile is attached before input to both HostDriver and DeviceDriver in isolated diagnostic probes. Snapshots immediately before query admission and at explicit 10000/50000 event caps are subtracted. This removes initialization from cumulative calls and self/inclusive time; maxima are not subtracted. Values are CPU-program wall nanoseconds, never simulated latency or hardware power/performance. Inclusive totals must not be summed.

At 10000 events: no sense-order callbacks, 1405 request-link callbacks. At 50000 events: 19102 sense-order callbacks and 4080 request-link callbacks; 4256 device-pump calls take about 1.221 seconds of instrumented self time on this run. This is incomplete-prefix profiling on the indexed build. It identifies phase-dependent fanout/recheck work; it does not establish the fraction of whole-run runtime, an optimization speedup, or CHECK overhead.

At both caps, profiled and unprofiled primary stdout is byte-identical, as are all non-profile diagnostic lines. Both deliberately terminate at the diagnostic cap. Normal simulator source is unchanged. Actual 120-second matrix failures remain archived separately; the unchanged full matrix continues with a 600-second execution budget. No readiness/ordering callback is removed or merged based on these observations. Calibration and performance gates remain closed.

Next target: accepted-stage / prior-sense repeated checks after bank-order notifications. Any optimization must retain full output/device-digest differentials, callback ordering semantics, reset behavior and negative tests. No assertion of completed optimization is made here.
