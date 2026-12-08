# Same-memory selector development screen

## Terminal evidence

Version 1 stopped before real-query benchmarking because its shared library
lacked an explicit libcudart dependency (`cudaGetErrorName` unresolved). Its
source, binary and failure record remain intact. Authorized version 2 linked
libcudart explicitly, passed CPU loader checks, and completed the full screen
in 32.8341 s. GPU ownership was verified released.

Mean of 24 query/width wall medians, using the same specialized complete-eight
ADC, actual resident corpus and predeclared R20k/50k/100k grid:

| Implementation | Producer wall (µs) |
|---|---:|
| Old bounded exact |848.454|
| Standard primitive optimization, exact |585.344|
| Fastest repaired AIR (radix11) |1098.721|
| Fastest bare AIR (Auto), arbitrary boundary ties |1019.387|

Bare AIR is a legitimate alternative; its slower time, not differing ties,
explains why the exact implementation is selected. Native sets passed threshold,
uniqueness and input-value consistency checks. Auto's sets were stable across
repeats/events in 21/24 query/width groups. The independent CPU reviewer audited
39 distinct Auto sets and 24 exact controls: raw top-10 IDs/distances agreed in
all cases. This is an eight-query development diagnostic, not independent-test
qualification. All actual differing sets remain archived remotely.

The feature winner is bare Auto top-10: mean query-median wall 88.451 µs and
event interval 83.716 µs. These cover returning ten GPU values; downstream
reduction, transfer and model inference must still be charged. Selector RMM
peak was at most 7,174,784 bytes, below the common 512 MiB limit; standard
selector persistent payload is 2,501,900 bytes. Device ledgers retain the other
common allocations.

Frozen `resident6/strong_selector_policy_v1.json` selects main `standard`, feature
Auto, and `exact_score_index`, SHA
`1c6ac29785b01aff8f573b4554046e975877be7ad75312cfa09c9dc5d51406bb`.
The adapter has one common budget and one RMM owner; combined interface
validation is delegated to the next extractor's exposed-query preflight, not
claimed complete by this manifest. No heldout query was used in this screen.
Compact local evidence: `selector_dev_v2_summary.json` and
`strong_selector_policy_v1.json`. Detailed arrays remain remote.

This screen qualifies the fastest measured compatible implementation in a finite
comparison. It does not establish a globally strongest GPU top-k method. No
heldout queries or new recall evaluation are part of the screen.

Candidate implementations are the existing exact bounded radix selector; an
implementation of ordinary warp-aggregated histogram, hierarchical exclusive
scan and ballot compaction; and installed cuVS 26.8.1 algorithms Auto, radix8,
radix11, and radix11ExtraPass. The cuVS outputs receive the same optimized
threshold-based exact tie repair. Every final set must match `(FP32 ADC score,
routed input position)`. Bare arbitrary-tie cuVS remains a legitimate separate
ANN baseline, but does not inherit this fixed-output qualification.

The [cuVS public API](https://docs.nvidia.com/cuvs/user-guide/api-guides/other-ap-is/k-selection)
supports explicit algorithm selection. Installed RAFT's
`raft/matrix/select_k_types.hpp` identifies the radix variants as AIR Top-k and
warp variants as GridSelect; see also the
[RAFT matrix-ordering documentation](https://docs.nvidia.com/raft/26.12/cpp_api/matrix_ordering/index.html).
The old C API control used Auto and a slower repair, so that result did not
exhaust these compatible choices. A C++20 g++ bridge calls the installed public
API, without private handle reinterpretation or a new CUDA compiler installation.

The installed CUB DeviceTopK header is present but documents an unordered,
nondeterministic output requirement. Exact score/index semantics would need a
composite-key implementation or repair. [RadiK's authors' artifact](https://github.com/leefige/radik)
is another relevant implementation not measured in this bounded screen. These
omissions remain explicit; neither an old full-sort comparison nor this screen
is an optimality proof.

Use the eight already exposed queries frozen by the prior N-quantile protocol:
864,1574,1956,214,20,1637,299,434. Widths are 10 (paid online feature extraction),
20000,50000,100000. The complete original 6 GB PQ8x6 index, original ordered
routes and specialized complete-eight-subspace ADC are fixed. Actual full GPU
score hashes must match the previously audited native score hashes. All real
query sets and synthetic all-tie/repeated-tie/boundary/extreme checks must match
independent exact partition plus lowest-position threshold ties.

Common persistent allocations include the complete corpus, canonical book,
global-index maximum-N score buffer, 144*100000-byte raw staging, complete LUT,
metadata, and a 256 MiB buffer written before measured calls outside timing.
That write is controlled conditioning, not proof of DRAM-cold inputs. Only one
selector's scratch is alive at a time. The allowed selector budget is at most
1 GiB and no greater than observed free GPU capacity after the common buffers
minus the 8 MiB driver reserve. RMM has a hard 512 MiB cap; record actual peak
allocations rather than charging an imaginary fully occupied pool. Every method
has the same allowed budget. Input, output, repair, allocator rounding and
context/module overhead remain in the physical device ledger.

All implementations receive warmup before their measured section. Preserve
three ordinary-launch wall observations per query/width and separate event
intervals for setup/LUT, ADC and selection. No timing substitution from the old
experiments; no CPU sorting or CPU threshold in the timed path. Canonical output
checks occur outside timing. Record fixed method traversal and all passes;
selection results describe this development sample, with no population or
heldout claim. Compile/JIT is excluded and recorded as setup.

Version 2 execution uses one remote process group under 600 seconds, 12 GiB host RSS and
256 MiB output bounds (expanded for every actual native set), exclusive GPU ownership, immutable old sources, and fresh
outputs. Root owns GPU availability checks at the user-requested ten-minute
cadence. Do not poll more frequently or launch while another task owns the GPU.
An error is preserved, not silently retried. Any subsequent implementation freeze
for train/calibration/test is a distinct root-reviewed step.
