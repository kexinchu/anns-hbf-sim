# PipeANN profile analyzer

`analyze_profile_trace.py` reads native instrumented JSONL plus its `.meta.json`; it never executes search, replay or device I/O. It preserves each query in `per_query.jsonl`, each traced request in `requests.jsonl`, and provenance/coverage in `summary.json`.

Use after the coordinator supplies the selected diagnostic run:

```sh
python3 /Users/kexin.chu/Github/paper-manager/Ongoing-Idea/bc-native-closedloop-2026-11-23/pipeann/analyze_profile_trace.py \
  --input /PATH/TO/SELECTED_RUN/native.L70.jsonl \
  --configuration /PATH/TO/SELECTED_RUN/configuration.json \
  --guard-manifest /Users/kexin.chu/Github/paper-manager/Ongoing-Idea/bc-native-closedloop-2026-11-23/pipeann/CQE_GUARD_BUILD.json \
  --require-complete-events \
  --output /PATH/TO/NEW_ANALYSIS_DIRECTORY
```

The actual native run must be `--kind instrumented --split profile --trace-limit 32` using the selected configuration. Detailed trace timings are diagnostic, never native timing throughput. Default metadata path replaces `.jsonl` with `.meta.json`; default configuration path is adjacent `configuration.json`. An existing output directory is rejected to preserve prior artifacts.

## Reported quantities

- All-query native submitted/completed request counts and bytes, with equality checks. Verified actual-submitted/successful-completed byte fields are populated only when recorded binary SHA matches the supplied independently audited CQE-guard build manifest; old unguarded files retain accounted values and null verified values.
- Per traced query: unique4KiB host page offsets, total/repeated page references and bytes, repeated identical intervals and overlapping reads; issued nodes not expanded and their requests/bytes; max and time-weighted host-observed in-flight counts; first-discovery-parent depth distribution; issue-marker→host-observed completion latency distribution including p50/p90/p95/p99 and every raw request value.
- In-flight area is integrated exactly over event timestamps and independently reconciled with the sum of all per-request observed latencies. Means use native-call, wrapper-call and first-issue→last-observed-completion windows separately. These are counts awaiting host observation, not actual hardware queue occupancy.
- Birth/parent/expansion order, aligned ranges, once-only node submission/completion, drained outstanding requests, full event/counter byte parity, max-inflight parity and returned-ID expansion provenance are checked. A malformed/truncated trace fails rather than producing approximate results.

`query_row` is an input-row identifier; original query IDs require the common manifest mapping. Issue markers precede reader submission. Completion events occur when the native FIFO-ready queue is consumed, so latency includes submission, device/OS/queueing and host-consumption delays. It cannot isolate device service or actual CQE-arrival time. Discovery depth omits ranking/control and memory-navigation dependencies and is not a full DAG or universal round count. Issued-but-unexpanded bytes are not automatically avoidable waste. Host4KiB pages are not NAND senses/HBF banks.

## Offline validation already completed

- Existing `affinity_nav.L100.jsonl`: all32 queries' counters reconcile (3357 requests,13,750,272 accounted bytes); only row0 actually contains events. Its105 requests exactly reconcile;105 unique pages,1 issued node not expanded,max8 outstanding. The other31 queries have explicit null event metrics.
- Existing paired4-query full trace:418 requests,1,712,128 accounted bytes; all event/counter, parent, completion and in-flight area checks pass. One query contains a genuine repeated4KiB page, so the repeat path is exercised by real trace data.
- Negative checks reject modified byte counts, a missing completion and an invalid discovery parent. An older metadata file without an explicit instrumented-core flag is rejected instead of silently upgrading provenance.

These old inputs came from HDD functional checks and predate CQE exact-length guards. Their times are not SSD/HBF evidence and their successful-completed-byte verification remains null. `PROFILE_ANALYZER_VALIDATION.json` binds validation to the script hash. Final selected32-query traces will be analyzed by the same script with complete-event coverage required.
