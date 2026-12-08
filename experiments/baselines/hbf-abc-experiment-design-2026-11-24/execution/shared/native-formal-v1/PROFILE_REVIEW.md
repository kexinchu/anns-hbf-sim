# Independent native profile review

Independent read-only SQLite review passed. `review_profile_independent.py` uses an event sweep rather than importing the original interval-union implementation. Run with Python/NumPy; no CUDA or remote access is used. Results are in `PROFILE_REVIEW.json`, command output in `profile-review-command.log`.

## Confirmed interval accounting

The capture contains one NVTX/runtime host thread and one GPU process/context/device, with GPU work on streams 7 and 13. All 29 kernels have runtime correlation IDs. Independent sums exactly match `profile-analysis.json`:

| Captured quantity | Time |
|---|---:|
| NATIVE_SEARCH + NATIVE_REFINE host NVTX interval union | 12.945324 ms |
| GPU kernel union within those intervals | 1.436773 ms |
| All recorded kernel/memcpy/memset activity union within them | 1.443718 ms |
| NVTX time not covered by recorded GPU activity | 11.501606 ms |
| Runtime API interval union within compute NVTX | 5.774605 ms |
| Compute NVTX outside recorded runtime APIs | 7.170719 ms |

The union correctly avoids counting overlapping GPU streams twice. `FUNCTIONAL_H2D` is outside the selected compute ranges. The original analyzer is valid for this capture; before reusing it with multiple processes, filter NVTX rows by target process too, rather than only checking that target process is among observed NVTX processes.

## Interpretation limits

The 11.501606 ms gap is **not** established removable CPU-launch overhead. Runtime observations include device-property queries (1.486599 ms), frees (1.386387 ms), three launch-API classes (about 1.161 ms total), allocation, synchronization and transfer calls. Runtime API intervals can overlap GPU execution, and API wall duration is not CPU-active duration. The remaining 7.170719 ms outside recorded runtime APIs can contain Python/control/profiler overhead and other unclassified host time. Do not sum API time and GPU time as disjoint contributions.

The profiled first B32 window has 12.846464 ms of CUDA event envelopes; the unprofiled formal first B32 window has 5.109920 ms. The profiler run also differs in candidate sets for 5/32 queries, despite identical final top-10 answers. This is neither a low-perturbation timing sample nor a strict fixed-trace paired experiment. Its kernel/gap proportions cannot be applied to unprofiled 4096-query timing as savings.

Within this diagnostic capture, `search_kernel` is the largest active GPU kernel (1.325219 ms). This supports locating work to inspect next, but not classifying the unprofiled bottleneck as ALU throughput, local-memory bandwidth, memory latency, occupancy, or CPU launch. No SM utilization, memory-throughput or occupancy conclusion follows from interval unions alone.

## Formal conditional result and zero-read bound

For 4096 formal queries, recall is **0.967578125**, search/refine CUDA-event envelopes total **479.511839 ms**, and **P3读完成路径时间 is 3.088290 ms**. This read-completion path includes modeled sense, Core, link, local destination writes and queueing. It is not pure media service time, and it is not measured HBF time.

The path occupies **0.639927%** of this serial conditional completion clock. Holding the candidate path, GPU event costs, batching and all other costs fixed, eliminating the entire modeled read path gives at most **1.0064405×** speedup. This is a conditional elimination bound for **resident CAGRA, 8 GiB, B32, this serial pilot**. It does not bound gains from changing computation/representation/organization, nor apply to smaller budgets, nonresident decision structures, different concurrency or target GPUs. The event envelopes themselves are not pure kernel service.

The code/graph residency control and raw same-window sharing are useful baseline evidence. Cross-window raw caching and the strongest asynchronous implementation are still absent; this review does not establish whether a new HBF design is necessary or unnecessary.
