# Correctness argument for ready-only mixed scoring

This establishes execution of the specified approximate graph-search semantics, not exact global nearest-neighbor optimality. Recall is measured separately against audited ground truth.

## The invariant at a navigation boundary

The frontier is exactly the top128 (FP32 inner-product key, original ID tie break) of the previous frontier plus every page committed by completed waves. No scored-but-uncommitted key is visible to navigation. Every committed page has one cached materialization and is marked seen; every expanded node is tracked separately. The GPU context and event simulator agree on the count of committed speculative pages.

## Dispatch snapshot

Demand admission is evaluated before piggyback selection and uses the unchanged1024-page batching/tail/pressure conditions. The mandatory prefix is taken first. Appended pages must be from the same query, state3 (HBM visible), nonrequired and not scored. Stale promoted entries are removed before selection. The activePref set contains all uncommitted speculation and is capped64, so the snapshot cannot exceed64 and cannot overwrite speculative key storage. No queued or in-flight request is appended. Readiness after the snapshot cannot mutate the running job.

The independent event audit reconstructs state3 from physical-completion events and checks the snapshot count against all visible nonrequired requests. Each score start additionally checks its individual request state and category. Runtime state transitions prevent duplicate membership.

## Mixed kernel

Within a query, one kernel reads the concatenated demand prefix and speculative suffix. All records use the same FP32 lane reduction as the baseline. The mandatory prefix is written at the current wave demand-key offset; the suffix is written at the current speculative-key offset. The previous frontier is copied only by the first demand score batch. Both offsets are set before graph launch and remain private to that query context. Separate queries have separate buffers and offsets.

One advance kernel allocates/cache-maps all pages in the batch. The physical-model frame for each page is freed only at the measured score completion. For a required page, remaining decreases and the page enters waveScored. For a speculative page, remaining is unchanged and the page enters specScored. Thus speculative work cannot falsely satisfy the condition for merge.

## Commit and promotion

Only remaining==0 admits the merge. It snapshots specScored and validates that the GPU speculative key count matches it. The commit kernel appends those keys and marks their pages seen; existing exact top128 selection then executes once. On completion, both sets move to state6, and activePref is released for speculative pages. Only after this event can navigation run. The CPU replay independently reconstructs this union and its reference top128; it checks the next GPU demand/proposal sets and the final top10 IDs. It does not export and compare all128 GPU frontier keys at every merge. Exact merge logic is unchanged from the prior implementation; the new mixed-score offsets and category separation are also reviewed directly.

An unscored prefetch may become a required page at the next navigation boundary; its required/urgent flags change without issuing a second read. A scored prefetch cannot be promoted mid-kernel because that query is not navigating, and it is committed before the next navigation. The seen set then prevents rediscovery as a demand. This rules out double scoring and ambiguous ownership between demand/speculative queues.

## Termination and time

Normal frontier exhaustion returns the committed top10. Queued speculation is cancelled; visible unscored data is discarded; issued HBF/HBM operations complete and release frames even after return. A delayed-notification diagnostic explicitly tests return-before-drain. Shared physical contention and nonpreemptive GPU batches remain in the modeled timeline.

There is no algorithmic wait for unready speculative pages. There can still be a longer nonpreemptive mixed kernel because extra ready pages are computed, and unrelated B8 work can occupy the shared executor. These are measured costs, not claimed to vanish.

## Trace encoding

For a mixed demand dispatch, gpu_batch_start.page records backend kind3; gpu_batch_done.page retains scheduler kind0 (mandatory score). They refer to the same gpu-batch id. The event auditor attributes the busy interval from the start event and individual score events retain each request's required/speculative category. This encoding difference does not create a second task or a second scoring launch.
