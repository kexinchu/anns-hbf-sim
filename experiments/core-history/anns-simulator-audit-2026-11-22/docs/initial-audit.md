# ANNS simulator foundation audit and minimal closed loop

Date: 2026-11-22. Status: **CPU functional/causal fixture passed; performance experiments remain disabled.**

## Decision

Use **EventLab as the online HBF execution foundation**, with an application-side coordinator. Reuse **HBXim's HBM device** behind an explicitly serialized adapter for this first correctness fixture. Do not merge entire simulators or inherit their calibration claims. This selection is for the current explicit HBF-to-HBM staging architecture, not transparent GPU loads or near-storage distance computation.

All four repositories are pinned in `pins.json`; `bootstrap.py` rejects revision drift and dirty donor checkouts. Donor source is unmodified. Local code is in `src/`; raw receipts and checks are in `results/`.

## Actual-source findings

| Repository | Audited implementation | Finding and reuse decision |
|---|---|---|
| EventLab | `include/hbf_eventlab/runtime/simulation_session.hpp`, `src/runtime/simulation_session.cpp` | `advance_before` has an exclusive endpoint; `request_yield` stops on completion/capacity feedback; `resume_feedback` grants a single same-tick continuation. Ordinary input cannot enter an already-started tick. These are useful concrete contracts for completion-dependent ANN requests. Selected. |
| EventLab | `src/runtime/read_path.cpp`, `bank_cache.cpp`, `command_admission.cpp`, `link_buffers` interfaces | Read result storage is reserved before issue, physical address is pinned, payload identity is sampled at issue, and stable result ownership precedes physical lease release. Reuse these lifetimes and finite-resource semantics. Host is an interface role; running this code on a CPU does not impose a modeled CPU round trip. |
| EventLab | `docs/scope_and_limitations.md`, `execution_configuration.hpp`, `host/workload.hpp` | Core channels remain ideal; shared die ports are incomplete. Payloads are symbolic DataTokens. Fixed media delays, overhead bytes and finite buffers are scenario parameters. Tick = **1 ps**. Must add internal transport and byte-bearing adapter validation before performance use. |
| HBXim | `src/physical/hbm/hbm_device.hpp/.cpp` | ACT/PRE/RD/WR timing gates, bank/row mapping, finite queues, FR-FCFS, `enqueue`, `service_before`, `take_completions`, `pump`. Reuse as separately tested HBM component. `issue()` pumps to completion; using it as an asynchronous callback would be wrong. Our adapter intentionally serializes requests and converts ns to ps with upward rounding. |
| HBXim | `src/physical/simulation_session.cpp`, `run_batch` | Full DAG is prepared; ready nodes are processed by ready time. HBM can be deferred; non-HBM calls return modeled completion receipts. Next batch frontier is at least the prior batch's last issued arrival. This supports declared DAGs but is not a general external event callback interface. Future work in a batch can constrain later dynamically discovered requests. Do not use one giant prerecorded ANN trace as a closed-loop substitute. No CTest suite is registered in this pinned top-level CMake file. |
| FlashLab | `src/physical/hbm/hbm_device.hpp`, `tests/cpp/hbm_channel_model_test.cpp` | Actual current HBM identifies itself as **channel-aggregate-v2**, with service quanta/grouped channels and controller-buffer traffic. It is not the pinned HBXim command-level implementation. Reuse concepts and test cases, not binary interfaces or presumed validation transfer. |
| FlashLab | `docs/guides/session-memory.md`, session executor | Common executor still retains full decoded vector/DAG/ready queue. Documentation explicitly distinguishes storage improvements from bounded-window streaming. Useful as a transaction/capacity reference, not chosen as online coordinator. |
| SlugLab | `src/cuda_runtime/context.cpp`, `src/cuda_runtime/device/hbf_device.cu`, `docs/ucie/README.md` | Optional UCIe route must be selected explicitly; device path waits for reference completion and then a modeled target using GPU clock/sleep. Reuse later for access coverage and real-GPU functional integration experiments. Waiting overhead, resource occupancy and injected time require separate validation. A real GPU run does not automatically certify target HBF timing. No CUDA build/run was attempted on this Mac. |

FlashLab and SlugLab were inspected, not built or certified in this run. HBXim and EventLab were compiled successfully. EventLab's CPU test configuration passed **500/500** tests; this is software verification, not silicon validation.

## Implemented slice

The executable runs a 256-vector, 32-dimensional integer IVF fixture with four fixed centroids, two probed lists and top-10 reranking. Two query arrivals share one or two 4 KiB staging slots. The whole database is 32 KiB. This small synthetic workload is deliberately not a BIGANN quality or capacity result.

Path:

1. Install eight pages through EventLab's normal write lifecycle; setup is outside the query window.
2. Submit query arrivals; charge HBM centroid reads and a synthetic producer duration.
3. At producer completion, calculate nearest centroids and release actual candidate-page addresses.
4. Reserve a free slot before HBF submission. When both slots are occupied, retain pending work.
5. HBF completion yields the session. Reserve an HBM write; data becomes visible only at that write's completion.
6. Issue an HBM read, then a synthetic GPU service interval; CPU executes actual integer L2 on staged bytes at completion.
7. Release the slot only after consumption, allowing the next page request to be issued. Charge result writes and final selection service before query completion.

The coordinator never advances EventLab past an outstanding external event without allowing completion feedback to interrupt and recompute the next boundary. HBM requests and synthetic GPU intervals each use a shared serial resource. This serialization is an explicit fixture policy, **not a calibrated concurrency model or performance bound**.

The backend checks symbolic data identity. A separate immutable CPU backing array supplies actual payload bytes using the **submitted byte address** after HBF completion and HBM visibility. The consumer checks every vector, not only the final answer. This validates adapter addressing and visibility; it does not prove a byte-level physical NAND implementation. CPU backing/reference storage is not claimed to reside in GPU memory.

HBM model capacity is 1 MiB; staging occupancy is exactly 4 or 8 KiB. Metadata and real CUDA allocator accounting are not implemented. GPU durations, HBF timings and HBM defaults are uncalibrated fixtures. Effective EventLab configs are emitted per case; HBM defaults are bound to the pinned source plus the explicit capacity override in `anns_loop.cpp`.

## Executed validation

- Upstream EventLab: 500 CPU tests passed (`ctest-eventlab.log`). Python experiment tests disabled; Debug build.
- HBM component: mapping round trips, analytical cold single-burst timing, cross-burst byte expansion, capacity rejection, non-monotonic arrival rejection, and same-lane contention (`results/hbm-contract.json`). No physical HBM calibration implied.
- Five closed-loop cases: default, one slot, slow sensing, slow consumer, delayed producer. Each has two queries and independent Python IVF top-k verification.
- External trace checker: producer-before-issue, HBF completion-before-fill, fill-before-visibility, visibility-before-read/compute/consume, slot protection, time monotonicity, serialized resource exclusivity, traffic conservation and final drain.
- Repeat execution must match the complete default event stream exactly.
- Three code fault injections must fail: early consume, corrupted bytes, wrong submitted address. Two trace mutations must fail: missing HBM write and visibility moved into the past.
- Delay interventions change completion times in this fixture while preserving answers; this checks feedback consumption, not speedup or device accuracy.

Per run: 32,768 logical HBF read bytes; 33,024 HBM write bytes; 33,792 HBM read bytes. Logical HBF bytes are not wire bytes or NAND sense bytes. Each normal trace has 71 events. See `results/verification.json` for machine-readable outcomes.

Development failures were resolved, not treated as device failures: initial setup submission exceeded a 256-fragment host input budget; the setup budget was explicitly raised to 512 (eight initialized pages), while query admission remains bounded by staging slots. A diagnostic field name was corrected during compilation. These do not establish a performance improvement. The initial overwritten development stderr is not presented as a preserved raw artifact.

## Modules still required before performance work

| Priority | Missing module | Acceptance condition |
|---|---|---|
| P0 | Target hardware/interface contract | Freeze GPU model, actual HBM generation, HBF geometry and internal links as one coherent profile; every parameter has units/source/evidence status. No mixed-paper best-case device. |
| P0 | Real GPU executor | Execute actual producer/gather/distance/top-k; validate native outputs, access coverage, CUDA events, copy ordering and clock separation. The current CPU integer executor is only a functional oracle. |
| P0 | Concurrent HBM/GPU integration | Replace intentional serial adapter with bounded asynchronous admission and shared HBM traffic. Verify no future reservation invalidates newly arriving work; avoid counting kernel memory stalls twice. |
| P0 | HBF internal transport | Add finite die/core-channel bandwidth, contention and relevant scheduling; validate page cache versus response-buffer lifetimes and sector/full-page paths. |
| P0 | Capacity accounting | Reserve metadata, staging, queues and workspaces; verify actual peak device allocation. Functional backing arrays must remain outside residency claims. |
| P0 | Held-out calibration | GPU/HBM component and combined traffic measurements on target hardware; separate training/validation workloads. HBF remains conditional until appropriate hardware evidence exists. |
| P1 | Native ANNS integration | Connect a real IVF/PQ producer and full candidate ID layout; then graph-search address dependencies. Preserve ties, index metadata and Recall semantics. |
| P1 | Serving harness | Open-loop arrivals, admission/backpressure, continuous state, warmup policy, queue lengths, timeouts, unfinished requests and P99 confidence intervals. |
| P1 | Differential backend checks | Align supported subsets with an independent reference; do not compare unmatched buffer/order/address policies and call differences bugs. |

**Performance gate stays closed.** Passing these small software tests neither validates HBF throughput nor reinstates prior HBF optimization/necessity conclusions. No GPU load, remote experiment or performance sweep was launched.

## Reproduce

Requires C++20 compiler, Python 3.10+ and CMake >=3.20. A temporary Python environment supplied CMake 4.4.5 for this run; no system installation was changed.

```sh
python3 bootstrap.py
cmake -S . -B build-loop -DCMAKE_BUILD_TYPE=Debug
cmake --build build-loop --target anns_loop hbm_contract -j 4
./build-loop/hbm_contract > results/hbm-contract.json
python3 verify.py

cmake -S vendor/EventLab -B build-eventlab -DBUILD_TESTING=ON -DHBF_EVENTLAB_EXPERIMENT_TESTS=OFF -DCMAKE_BUILD_TYPE=Debug
cmake --build build-eventlab -j 4
ctest --test-dir build-eventlab --output-on-failure -j 4
```

`verify.py` overwrites its named result files when explicitly rerun; archive the results directory first if preserving multiple runs. Donor licenses remain in their pinned repositories; EventLab is Apache-2.0, HBXim MIT. No upstream push/merge was performed.
