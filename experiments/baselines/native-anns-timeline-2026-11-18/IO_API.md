# Native direct-I/O API

Native implementation with completed tiny-file CPU correctness checks on kexin-server. Original V1 passed10 tests (`IO_TEST_RESULT.json`, `IO_TEST.log`). V2 adds ordinary round-robin submission across disks and passed11 tests, including explicit cross-disk ordering (`IO_TEST_RESULT_V2.json`, `IO_TEST_V2.log`). The implementation agent compiled V2 remotely and copied it to `native_io.so` only after all tests passed; old remote `native_io_v1.so`/`native_io_v1.cpp` and original certificate remain preserved. Tests cover namespaces, coalescing, cross-page gather, event bounds, invalid input, eight concurrent callers, cache hit/eviction and short-read/EOF draining. Certificates bind exact script/library/source hashes. These tests do not validate ANNS outputs, throughput, real-corpus layout or GPU behavior; parent must check those separately.

Build on Linux: `g++ -O3 -std=c++17 -shared -fPIC -pthread native_io.cpp -o native_io.so`.

All public struct fields are `uint64_t`, in the listed order. Each struct is exactly 80 bytes; use `ctypes.c_uint64` ten times. No packed attributes or hidden padding.

```
IoStats: pages, hits, extents, read_bytes, start_ns, done_ns, error,
         events_written, cache_entries, cache_capacity
IoEvent: enqueue_ns, start_ns, read_begin_ns, read_end_ns, copy_end_ns,
         disk, first_page, length_pages, requested_pages, worker
```

```
void* io_create(const char* path0, const char* path1, int workers,
                uint64_t cache_bytes);
void io_destroy(void*);
int io_read(void* ctx, const uint64_t* sorted_unique_keys, size_t n,
            uint8_t* page_output, int gap_pages, int max_extent_pages,
            IoStats* stats, IoEvent* events, size_t maxevents);
void gather_records(const uint8_t* pages, const int64_t* page_indices,
                    const int64_t* within, uint8_t* records, size_t n);
```

`io_create` returns null on error and sets errno. Load with `ctypes.CDLL(..., use_errno=True)`. It opens both files read-only with O_DIRECT and CLOEXEC and creates persistent worker threads. Workers may be 1–128. Each owns a reusable page-aligned 1 MiB read buffer, charged separately from the cache budget. Destroy only after all callers finish; concurrent destruction is unsupported.

`io_read` is safe for concurrent callers when their output, stats and event arrays are distinct and remain alive until return. Keys must be strictly increasing and unique: `key = (file << 38) | file_local_page`, file 0 or 1. Each output page occupies exactly 4096 bytes at the corresponding input index. Output itself need not be O_DIRECT-aligned: reads go into worker buffers, followed by a charged copy. Nonzero return is failure; error is errno-compatible and output must not be consumed. Short/failed reads fail the batch; other submitted jobs are drained before return.

`gap_pages` is the permitted number of intervening pages between requested misses (0–255). `max_extent_pages` caps the whole merged extent (1–256). No extent crosses files. Gaps are actually read and included in read_bytes; only requested pages are copied/cached. Extents are submitted round-robin between disk0 and disk1, retaining ascending address order within each disk; event rows follow that submission order, while output pages still follow input-key order. Across concurrent batches the common bounded FIFO queue has at most workers×4 pending jobs; producers wait for admission. Per-caller request/job metadata still scales with that caller's page count and must be included in the host-memory budget. There is no in-flight deduplication across callers.

The cache is one shared thread-safe LRU. It reserves `floor(cache_bytes/4160)` entries. Fixed allocations comprise 4096-byte payloads, 24-byte slot metadata on the expected ABI, and a fixed open-addressed int32 hash table at <=50% load. The implementation checks actual array payload sizes against cache_bytes. Container object/allocator fixed overhead and context structures are additional; this is not a whole-process RSS guarantee. No per-entry allocating map or linked-list nodes are used. Every get/put updates LRU under its mutex; all costs remain inside io_read/event timings. Concurrent misses may duplicate a physical read and insertion, legally. Cache zero disables it. Each new context starts cold; reuse explicitly shares warmed cache. No global OS cache manipulation occurs.

All timestamps use CLOCK_MONOTONIC nanoseconds and can be compared to Python `time.monotonic_ns()` on the same host. enqueue_ns is recorded before waiting for bounded queue admission, so start_ns−enqueue_ns includes that backpressure and worker queue wait. read_begin/end bracket actual pread calls; copy_end includes output copy and requested-page cache insertions. The returned read_bytes sums bytes actually returned by pread, including gap reads; extents counts the planned miss extents. Cache hits have no IoEvent; their processing is included in stats start/done and hits. events_written counts the first recorded extents, preserving submission order. Allocate at least n events to retain every possible extent. Event worker is zero-based.

The gather routine copies 132-byte records. Caller guarantees 0<=within<4096, valid page indices, and for a crossing record that its next physical page appears immediately after its first page in the compact output array. Sorted unique keys plus inclusion of every crossing successor ensure this invariant. No validation or allocation is performed inside gather; parent must verify keys/masks/record IDs and compare output against direct raw records in a smoke test.

Recommended remote tests before measurement: two files with deterministic multi-page payloads; exact adjacent and gapped reads; cache cold/warm/eviction; a cross-page record; two simultaneous io_read callers; malformed keys; EOF/short read with all workers draining; event monotonic ordering and full output equality. Then verify real dual-NVMe records against the existing index and candidate quality.
