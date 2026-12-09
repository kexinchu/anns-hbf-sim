# Ordinary async-depth / cache-budget reallocation

This is a separate extension after the original 32-inflight-cap experiments. Those measurements remain valid within their stated cap, but that cap is not a physical NVMe limit. The approximately 1% cache-hit result motivates reallocating cache payload allowance to ordinary asynchronous concurrency before claiming any irreducible residual.

Keep the actual GPU index and scratch, eight preallocated host query slots, original candidate/rerank outputs, two ring-owner threads, O_DIRECT and fixed-file/fixed-buffer backend4. Allow active queries4/8 using the same preallocated slots. Test:

| Native inflight | Cache payload cap MiB | Existing aligned read-buffer MiB | Sum MiB |
|---:|---:|---:|---:|
|32|1024|32|1056|
|64|992|64|1056|
|128|928|128|1056|

The native constructor's `workers` argument must be at least `inflight` and may therefore be128. For backend4 it remains a validation/capacity argument; the actual native thread count is two, never128. The eight Python I/O caller slots remain unchanged. Pinning rises from32 to128MiB within this declared payload reallocation. Record actual ring mappings, registered buffers, cache allocation and read traffic separately. Unknown kernel metadata is not zero; equal payload allowance does not mean exact equality of all host/kernel memory costs.

Use the unmodified existing native library and `native_service.py`; a new independent driver preserves its own source/config/hash. Never replace a source imported by an active run. Develop on the fixed64-query screen using depth32/64/128 × active4/8 × gap2/8/32 in forward and reverse order (36 cases). Extent cap is64 pages for gap2/8 and256 for gap32. Confirm a selected configuration against a same-active/same-gap depth32 control and the old depth32/active4/gap8 anchor on the fixed1024-query cohort; retain every run and device slow state. If selection changes the service-level recommendation, also run an actual open-arrival window with complete drain and unchanged query outputs. Distinguish a resource-reallocation win from a pure API win.

Independent audits verify this new contract from its own manifest; they must not silently apply the earlier per-component32-slot cap. All comparisons include actual cache hit/read-byte counts. Fine profiling and root monitoring coverage remain explicit. No controller, firmware, APST, filesystem or persistent system setting is modified.
