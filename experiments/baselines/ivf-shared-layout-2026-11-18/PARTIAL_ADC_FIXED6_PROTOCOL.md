# Fixed-resident-index filter-strength screen (source preparation)

Execution checkpoint: the single authorized GPU run completed successfully in
122.31291662 s, with 1,728 measured rows and 64 legacy score/candidate parity
checks. Watchdog peak process-group RSS was 7,800,201,216 bytes. Both processes
and the GPU context were verified absent afterward. Root freeze SHA is
08a3f510f5e79019ac2ba208ef90a254afae86e982d1ac6104c744027351150c;
producer complete SHA is
065c69e87c8e01ce8dbd8cd57b2be8b31eecd43e8814014c69da2a0e20422378.
Independent raw union quality and exploratory LOO analysis are a separate
pending stage. No speed/quality-qualified design conclusion is recorded here.

Attribution caveat: partial kernels specialize six-bit unpacking and masks at
compile time, while depth 8 deliberately uses the unchanged generic legacy FULL
kernel. Their measured ADC difference therefore combines active-term reduction
and specialization. A pure active-depth attribution would require a matched
specialized depth-8 control. No hardware bandwidth conclusion follows from the
current events, and no such extra run was silently added.

This is an exploratory experiment on the already exposed uniform 64 queries.
No new query cohort, fresh confirmation, index training, or physical rewrite is
authorized by this protocol. Execution awaits root review and an explicit frozen
run authorization. Preserve all existing sources and artifacts.

The original full-resident PQ8x6 index, canonical codebook, ordered 317-cell
routes, query values, raw layout, and original-ID exact-distance tie rule remain
fixed. Active subspaces are nested and balanced between the two IMI halves:
4 = {0,1,4,5}; 6 = {0,1,2,4,5,6}; 8 = {0,...,7}. Sum selected LUT terms in
ascending subspace order with native float32 arithmetic. Partial ranking is an
empirical proxy, not a certified lower-bound pruning policy. It can miss good
vectors; an unsuccessful screen rejects this proxy, not all adjustable filters.

Freeze the nine configurations depth {4,6,8} x R {20000,50000,100000}. Allocate
the same complete 6 GB corpus, complete eight-subspace LUT, 144*100000-byte raw
staging allocation, and one fixed maximum-N full-score/select arena for every
configuration. Do not resize by R, add tiled fallback, or resample queries.
Maximum N is the sum of the largest 317 cell sizes over the complete index,
not the largest query in the measured sample. Depth 8 uses the unchanged legacy
FULL kernel; partial-depth kernels compile their masks as constants.
Preflight every query N >= 100000 and the fixed full arena fits. All raw-stage
allocations are placeholders in this producer-only screen; no raw compute
measurement is inferred from them.

Before any nine-arm timing, depth 8/R50000 must reproduce all 64 previous
actual GPU score hashes from native_training1917_v1/parity.json and the original
ordinary-serving candidate positions, including all three historical passes.
For partial-score arithmetic, independently replay eight query samples frozen
before output inspection: sort (N,qid) and select ranks 0,9,18,27,36,45,54,63.
CPU compute the complete LUT with explicit sequential float32 operations and
compare native LUT bits, then unpack six-byte codes independently and accumulate
the selected terms in order. Each actual selected set additionally must equal
the exact lexicographic (actual GPU score, routed input position) top-R. For each
depth require R20k subset R50k subset R100k. No cross-depth nesting is assumed.

Record three unprofiled whole-wall passes per query/configuration, preserving
every pass; whole-wall includes routed-query packing/upload, metadata/LUT,
scan, selection, and final synchronization. Use a separately executed event
diagnostic for metadata/LUT, scan and selection. Those intervals are not a
replacement for whole-wall or measured end-to-end search. Predeclare a balanced
configuration traversal and preserve the original query order on each pass.
Keep correctness copies and CPU work outside measured intervals. All nine
configurations receive an untimed warmup after legacy parity. Before each
measured call, write the same preallocated 256 MiB buffer outside the timer;
this is controlled cache conditioning, not proof of DRAM-cold code traffic
(including possible compression effects). Charge this buffer in the common
GPU allocation ledger. Do not quietly use warmed scores or input-specific
prepacking. No hardware byte/occupancy claim
without a working profiler. On current read-only inventory ncu/nsys were absent
from PATH and the checked standard installation locations.

After extraction, raw quality is independently evaluated remotely by reading
the union of the nine actual selected sets once per query, using integer L2 and
original-ID ties. Report strict-ID and distance-threshold recall separately.
The same fixed HBF model can replay actual addresses only after this quality
audit. Equal recall must be assessed from actual outputs; partial score depth
does not imply equal quality or proportional memory traffic. Hardware profile
sensitivity is secondary and must not select a winning configuration using
unreported model changes.

Required freeze closure includes producer screen, runner/watchdog, legacy
adaptive producer, bounded/tiled/radix selectors; original index build/audit,
codebook and code-file hashes; routes/64 membership and all historical candidate
references; native1917 complete/audit/parity; query and raw provenance. One
exclusive GPU context, fresh output, hard external timeout, host RSS/output
limits, source/input pre/post checks, and no automatic retry are required.
