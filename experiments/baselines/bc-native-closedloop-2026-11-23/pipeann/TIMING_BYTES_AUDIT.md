# Fixed-layout timing-arm bytes

Verdict: for the audited frozen guarded timing binary and this fixed SIFT1M128D/R64 read-only graph, each query's own `native_ios * 4096` is its submitted and successfully completed host read bytes. This includes repeated page requests and issued-but-unexpanded prefetches. Instrumented-arm bytes must not replace timing-arm bytes.

## Conditions and source proof

The loader reports node length772B,5nodes per sector, normal/dense I/O4096B. Both modes load the same raw graph for PQ/RaBitQ code and navigation variants. `include/ssd_index_defs.h:119–123` returns one SECTOR_LEN when nnodes_per_sector>0; `ssd_index.h:81–83` selects and prints these sizes. This conclusion is deliberately limited to that verified layout and frozen read-only build.

In timing `src/search/pipe_search_common.h:284–303`, the sole graph-read issuance lambda constructs the request using `read_io_size`, calls `reader->send_read`, then increments `stats->n_ios` by `read_io_size / SECTOR_LEN`. It counts issuance, not expansion. All seed and subsequent pipeline reads use this lambda. Lines437–440 drain all remaining in-flight requests after search termination; a discarded/unexpanded prefetched node is still counted and completed. Here native_ios is technically a4KiB unit count, and because all requests are4KiB it also equals the request count.

In timing `src/search/beam_search.cpp:123–127`, each constructed frontier request increments native_ios once, then blocking read_alloc completes the frontier. All request lengths are4096B here. In a larger-node layout beam native_ios would be request count, not4KiB units, and this conversion would be invalid without the actual per-request length.

The frozen build has READ_ONLY_TESTS and USE_URING. `send_read` bypasses the optional software page cache; `read_alloc` calls the reader directly. The shared CQE guard checks actual cqe.res==matching req.len for both blocking and asynchronous completions. Successful process exit plus full-drain query completion therefore supports completed bytes as well as submitted bytes. Failed/time-out/short-read runs are invalid. These are host-request bytes, not NAND traffic, sense counts, or device service measurements. Query counters exclude setup and common warmup.

Timing binary SHA256: `01ad8817c44a99132a17dd543706d85df940cd78ab25b35d9811f38858e31bfb`.
Timing pipe source SHA256: `a2b43ba34c9e3ce3c4c779b5507d6fa76463537523cb7f340bf2b154cc22229d`.
Timing beam source SHA256: `bdb0fba878621fedd2596afb635c34a2d1ab12a984cd626e86cf704460960e20`.
Source/flag snapshots: `evidence/timing-byte-review/`.

## Existing evidence, without new searches

The earlier paired4-query full-events trace reconciles418 requests,1,712,128 bytes, all request/event lengths4096B, and3 issued-but-unexpanded requests included in totals. Timing native_ios matches its instrumented counterpart query by query in this fixture. This establishes unit and coverage consistency for the fixture; it does not assume async control flow always remains identical under tracing. The older32-query pair also matches counters, but only one query has complete events, so it is not presented as32 complete-event validations. These legacy fixtures predate guards; their completion lengths are not retrospectively upgraded by this analysis.

Two existing guarded timing runs were read and validated independently:

- mode0 beam:256queries,7,084 requests,29,016,064 bytes.
- mode2 pipe:256queries,6,753 requests,27,660,288 bytes.

These two runs have different configurations and are extraction smoke checks, not a matched-performance comparison. Their raw files and hashes are retained under `evidence/timing-byte-review/mode0` and `mode2`; per-query extracted results are in `timing-bytes-validated-mode0` and `mode2`.

## Final extraction

Use `extract_timing_bytes.py --run /EXISTING/RUN --output /NEW/ANALYSIS`. It requires the exact guarded timing binary hash, successful monitor exit, timing metadata, complete query rows, mode0/2, loader-confirmed fixed layout and4096B requests. It preserves per-query counts and byte values plus input hashes. It neither runs queries nor changes adapters/binaries. Incompatible configurations fail instead of silently converting.

Detailed counter/event runs still provide dependency, unique-page and wasted-prefetch diagnostics. Report their query/quality/count differences from their paired timing runs because instrumentation can perturb adaptive async scheduling. Their latency and bytes are not substituted into the timing result.
