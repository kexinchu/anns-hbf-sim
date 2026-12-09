# Native read-completion audit

The upstream graph AIO path validates completion-event **count**, not every event's returned length. The upstream PQ AIO path also does not validate each `res/res2`; its io_uring path checks only `res > 0`. Earlier instrumentation therefore measures **submitted/requested logical bytes**, not independently verified completed bytes. The original two-query syscall proof established successful 4 KiB completions for that one run only.

The separately named `search_{control,metrics}_cacheplus_v3` adds the same minimal guards to both arms:

- Graph AIO: every completion requires `res2 == 0` and `res == original_iocb.u.c.nbytes`.
- PQ AIO: every physical root-I/O completion requires `res2 == 0` and `res == io_data.iocb.u.c.nbytes`; coalesced/cache-served vectors do not become extra physical completions.
- PQ io_uring: record the exact byte length at SQE submission in the stable `io_data` slot and require CQE `res` to equal that stored length.

Any mismatch exits before a successful run summary. In successful instrumented v3 runs for the supported aligned modes, `logical_completed_bytes_mean` equals the accumulated requests because each has a proven exact completion. This is host logical I/O, not NAND/internal-media traffic. Failed runs never supply performance evidence.

## Request metadata lifetime

In graph `execute_io`, the `std::vector<iocb> cb` belongs to the current chunk scope. Submission and the full `io_getevents` loop occur inside that scope, waiting until all chunk operations complete before leaving it. Thus `event.obj` still refers to a live original `iocb` while the guard reads its length.

PQ AIO completion `event.data` points to `m_io_data[i]`, allocated for the reader context. Its embedded `iocb` remains live throughout the context lifetime. The search waits until all vectors for the stage have completed before `read_pq_vectors_done`; slots are reused only by the next stage. The guard reads this stable slot, not an expired request stack frame. PQ io_uring uses the same stable-slot approach for the saved submitted length, not a pointer to a reused SQE.

## Scope and EOF boundary

The measured final-candidate scope is compact-resident, full-inline AiSAQ, auto-resident and page-aligned auto AiSAQ. Their query graph I/O is page-aligned; auto's rearranged PQ file is page-aligned. The final native selected points must be rerun on v3; historical v1/v2 counts remain labelled requested bytes.

Unrearranged external-PQ (`compact-aisaq`) is **not** included in the supported final-candidate declaration. Its file has exactly 8-byte header plus 32 MB payload, not a sector-padded length, and the native format validates that exact size. A valid final-vector read can request a sector crossing logical EOF and receive fewer bytes while still covering the vector. v3's strict guard may reject that legitimate boundary case. No index was padded or altered to bypass native format validation. Supporting this mode requires expected-return-length bounds from file size/offset, complete-vector coverage checks, and a separate actual-byte counter or explicit unknown completed-byte field; do not silently count the aligned request length as completed.

Private short-read fixtures are isolated under the experiment's home directory. An initial truncated graph/PQ fixture was rejected by earlier metadata validation; those failed test attempts are retained. The corrected private graph fixture passed metadata validation and exercised the completion guard, which rejected `res=0` for an expected 4096-byte read. No real index was truncated or modified.
