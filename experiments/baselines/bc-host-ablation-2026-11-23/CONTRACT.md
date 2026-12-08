# Host ablation execution contract

Scope: public SIFT1M, original exact truth, recall@10 >= .99, T8 on CPU32-39,
observed whole-process peak RSS <=512 MiB. Reuse approved cloudsys01 NVMe files;
new source/build/results in HOME. No device settings changed. CPU/NVMe only.
No HBF hardware or internal trace is available (user confirmed this turn).
H+state and new-device-action ablations cannot be executed on physical HBF.

Keep original final-v1 experiments immutable. New experiments use tune256 to
choose parameters with recall margin .9925, then freeze before five interleaved
test1024 blocks. The test cohort is previously exposed research data, not a new
holdout. Cache training uses existing independent native base-sample queries;
its provenance, count, runtime and memory are separately retained. No test/profile
trace chooses cache contents except explicitly labeled all-hit correctness controls.

Add ordinary combinations: native node plus reader whole-page cache in Starling/
Octopus; immutable trained whole-page cache plus existing async PipeANN. Also
compare optional early publication of observed out-of-order completions in PipeANN.
FIFO retirement and buffer reuse remain unchanged in that control. These are
local host extensions, not upstream claims or new controller features.

Patch guards require complete successful I/O, unique/range-valid top10, correct
FP64 distances and matched quality. Cache plus async execution can alter search
order: do not require identical answers for all variants or transfer counters
between variants. Keep actual per-run bytes and timing. Timing has no detailed
trace; detailed profiles run separately. New no-cache FIFO build and original
frozen binary are controls for implementation/instrumentation overhead.

Observed ready means declared candidate-pool eligibility or selected read, not
omniscient future demand. CQE observation is not physical completion/sense time.
The clock is process-wide monotonic nanoseconds. Cache hit completion means a
real 4096-byte copy has completed. Emit page, node, first-discovery parent,
selected-read, submit call, CQE-observed, publication and consumption events.
Record eligibility/host-pending snapshots without relabeling them device state.

Shared cooperative measurement.lock serializes all query windows. Compare same
epoch and retain anchors; do not normalize using historical SSD timings.
Five-block paired bootstrap ratio-of-medians, lower95%CI >1.10 for a >=10%
improvement claim; no familywise confidence claim. Finite tuning is not proof
of global strongest optimality. No kernel block trace is readable under current
cloudsys01 account; kernel queue and NVMe internal service remain unseparated.

Before confirmation, extend Pipe refinement to 16/32 query workers on the same CPU32-39 mask and same512MiB cap; compare with8workers. This separates query concurrency from the physicalCPU budget. Resource failures remain excluded, not silently granted more memory. Refine widths4/16 at8workers as well. This extension is fixed before observing test results.

Source-driven supplementary host control, declared before inspecting confirmation performance: fill all free slots of the current native adaptive window versus one read per loop. Use nav10/RaBitQ8,48000cache pages,8workers, widths4/8/16 and L50/60/70 on tune256; repeat3, margin.9925. Then freeze and use five fresh interleaved test blocks with identical-config fill-off and frozen original baseline controls. Charge every speculative read. This is a separate experiment epoch, not test-informed tuning or a controller action.
