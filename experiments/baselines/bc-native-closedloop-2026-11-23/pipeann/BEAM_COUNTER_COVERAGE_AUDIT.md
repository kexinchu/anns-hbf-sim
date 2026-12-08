# Beam counter coverage audit

Verdict: the frozen instrumented CQE-guard binary already measures native beam mode0. No new counter patch, rebuilt binary, adapter change or search run was necessary.

Frozen binary SHA256: `9357cf71f1a7f5ba61c67a8d10d2088796433ea5e673f95009afcf725b8a5e88`.
Frozen `src/search/beam_search.cpp` SHA256: `7086daa5cba15195f2d9ec532c9e1ea81b19a72c318fa0eb3635086686f27e26`.
Frozen reader SHA256: `dec31c08a291d022653dd84245297e3618c7ff1233a481d4903f535b259a8b56`.
Local evidence copies are in `evidence/beam-counter-review/`.

## Source evidence

- `beam_search.cpp:125–130`: one native IORequest per selected frontier node, `n_ios++`, `request_count++`, bytes += actual `io_size`, issue event with the constructed offset and length.
- `beam_search.cpp:134–138`: `read_alloc` blocks until all frontier requests complete; then one completed-observed count and actual `req.len` per request are accumulated, with a completion event.
- `beam_search.cpp:107–110`: each nonempty frontier increments `n_hops` exactly once; max-inflight records frontier size.
- `beam_search.cpp:147–152` and166–177: per-node expansion and first-discovery parent events are present, not just pipe events.
- `linux_aligned_file_reader.cpp:1094–1132`: frozen `READ_ONLY_TESTS` compile flag selects direct `read(read_reqs, ctx)`; none of these requests are satisfied by the optional native page cache. Thus logical requested bytes equal issued storage bytes on successful completion in this frozen read-only build. This interpretation must not be reused for a future cached build.
- `linux_aligned_file_reader.cpp:567–595`: frozen `USE_URING` path submits each request and consumes its completion. `user_data` identifies its request; lines559–565 require `cqe.res == req.len`, including negative/short-read rejection. A failed/incomplete process is invalid, never counted as a successful zero-I/O query.
- Driver dispatch passes each query's own QueryStats to mode0, then emits the per-query fields. Therefore `core_counters_enabled` is supported by the audited beam source, rather than being sufficient evidence on its own.

## Interpretation and admission checks

For each successful mode0 instrumented query require `request_count == native_ios == completed_observed`, bytes == sum of traced request lengths == completed bytes, event coverage as requested, and `expanded_nodes == request_count`. The trace analyzer enforces request/completion/expansion provenance and disallows zero placeholders disguised as complete traces. Use the selected run's configuration hash with CQE_GUARD_BUILD.json to confirm guarded completion semantics.

Beam completion timestamps are emitted **after the entire frontier blocking barrier**, in frontier order. They do not expose per-request CQE arrival order or device service time. Their issue-to-observation intervals include waiting for the slowest request in the frontier; time-weighted in-flight is a host-observation quantity. Pipe mode2 records FIFO-ready consumption. The two observations cannot be treated as interchangeable device latency distributions.

For beam only, `native_hops` really counts nonempty explicit blocking I/O batches, not full-DAG dependency depth. Pipe's native_hops zero does not mean zero dependency.

## Offline analyzer update

The existing v1 script and validation were preserved. `analyze_profile_trace_v2.py` adds mode-specific completion semantics and the explicit mode0 barrier count; it accepts only the two source-audited modes0/2. Existing4-query full pipe trace revalidates with418 requests and1,712,128 bytes. No existing instrumented beam event artifact was located in the previously saved correctness directory, so actual full-event beam reconciliation remains for the coordinator's selected profile. Source coverage is confirmed; a new empirical beam trace is not claimed here.
