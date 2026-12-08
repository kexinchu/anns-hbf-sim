# v9 concurrent full-search verification

This isolated rerun reuses the later v8 CUDA backend and HBXim adapter, not the serial v6 implementation. The simulator source is the user's `anns-hbf-sim/vendor/HBXim`; local and remote HBF/HBM device source hashes were checked equal before this run. No upstream simulator files were modified.

## Frozen workload and policy

- A6000 GPU1, batch size 1. First 10M T2I vectors, 200D FP32 inner product, degree64 graph, existing BFS page order; 3 complete vector/neighbor records per 4096-byte page. Beam128, expansion width64; 512MiB scored-page cache. This is the existing custom page-search implementation, not official CAGRA performance.
- Queries80–87 and112–143: 40 historical queries. These are not newly held-out quality validation. GT is exact top10 for the same 10M subset.
- Per demand page independently choose k=0,1,2,3,4 eligible entries from its top32 outgoing-page-frequency directory (descending count, page-ID tie break). Exclude cached pages and every current demand page. Union deduplicate choices, without refill based on other anchors' choices. All loaded nodes enter exact scoring and the candidate frontier. No future-query knowledge or physical A+1 adjacency.
- All known demand pages are eligible concurrently. Demand-first admission, global2048 frame credits, GPU scoring batches1024 or final tail. These parameters were selected in v8 on separate queries48–51; copy tuning records. All k share them. Frame credit spans HBF read, HBM write and GPU scoring. k does not bound query concurrency.
- A wave completes only after all its pages have been scored. No multi-wave speculative traversal. Ready batch execution overlaps independent reads. Live GPU results determine subsequent waves; no prerecorded search trace drives simulation.

## Baseline acceptance before primary run

Fresh k0 native run: 40-query recall0.985, mean0.66720685ms, max0.9057885ms (each query averaged over two warm timed repetitions). All answer IDs and read-page totals match prior v8. Gate mean<2ms, max<5ms, mean recall>=.95 passed. This threshold catches the prior hundreds-ms serialization artifact; it is not a claimed target latency.

## Simulator and timing scope

- Existing `HBXim HbfDevice::issue` and `HbmDevice::issue` return physical-model completion times. EventLab EventQueue enforces issue→HBF completion→HBM visibility→actual CUDA scoring→next search step. This is a device-level co-simulation, not the separate full EventLab 64B command/Host path.
- HBF: 3stacks;8channels/stack;1die/channel;4planes/die;16media lanes/plane;32subarrays/plane;16page-buffer banks/plane;4096blocks/plane;256pages/block;4096B+224B OOB. Sense20us; ECC/defaults retained;135GB/s raw ECC/channel;1024GB/s HBIO/stack;1096GB/s TSV/stack. Full resident logical mapping; read cache disabled; page-run acceleration disabled. Per-stack read queue depth2048, additionally constrained by the global2048 credits.
- HBM:8GiB modeled capacity,4stacks,16channels/stack,8Gb/s pins; refresh disabled; other existing defaults. Unique persistent cache writes use request-ID slots. GPU gather remaps functional backing storage; it is emulator work, excluded from hardware service. Actual CUDA scoring/merge on A6000 GDDR6 represents GPU service, not calibrated HBM GPU compute. No separate duplicate GPU-read traffic is charged.
- Full CUDA score/merge outputs are computed live; measured CUDA-event intervals reserve the simulated GPU. Measured search-control calls reserve control intervals. CPU event-simulator execution time is separately reported and never interpreted as ANNS latency. Device events model queuing, shared resources and overlap; no round×latency formula, fitted cost table, spin-wait injection or post-hoc subtraction.
- The modeled profile is an explicit research assumption inherited from v8, not a calibrated physical HBF prediction or an exact copy of the vendor server config. Preserve all config sources and binary hashes.
- Native all-resident search: two warm sweeps; profile repetition0 excluded from wall timing; repetitions1/2 timed. Simulator: one live full search per query/k, with separate warm query48. GPU instrumentation overhead is not subtracted.

## Checks and reporting

Compare all200 simulator query/k outputs to new native profile: IDs, recall, pages, demand pages and nonempty read waves. Check native repeat equality. Independent CPU navigation oracle on q80 allk and q86 k0/4 checks exact FP32 scoring, page selection and stop condition; include an invalid-page negative check. Audit first ledger's request lifecycle, finite frames, concurrency and actual overlap. Internal simulator assertions enforce page/byte conservation and drained queues on every query.

Report aggregate recall and mean latency, pages, nonempty read waves, CUDA distance service, merge/control and overlap separately. Only compare points whose measured aggregate recall>=95%; do not interpolate to exactly95%. No claim that each individual query meets95%. Additional no-overlap control is predeclared on queries112–119, k0 and k4, otherwise identical. It is a scheduling ablation, not an additive latency decomposition.
