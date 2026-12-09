# V2: compatible baseline and GPU calibration

A-demand = prior A. A-cache = score every newly read page, cache distances, admit only original A demand IDs into navigation. Its parents, demanded sets, pages, stopping, and answers must equal A-demand at identical L/width. Separate computed/scored state from discovered/navigation state. B/C retain page-mate navigation. Common dense-state budget includes a4B/node distance cache; reserve same16B/node/query for every method, no new uncharged cache. Graph/data/page layout unchanged.

First gate: independent small reference, ties, tail pages, repeat edges, cached later demands, all answer/parent/page identities; event ledger verifies computation readiness separately from candidate admission. No larger-run conclusion before this passes.

GPU: use only an idleGPU, check foreign compute processes before/after every measurement group, reject contaminated groups. No GPU0 use while busy. Own output and JIT caches on tmpfs because shared root is full; do not remove unrelated files. Export uses at most2low-priority CPU threads. Replay uses at most6nice19 CPU workers (execution revision after observing64CPUs,735GiB available and two simulations at~85MiB each; simulated resources unchanged).

Compare FP32 score kernels (warp/block dimensions, thread-per-vector versus warp-per-vector) and full-bitonic baseline versus CUB block-radix top-L output kernels, provided installed CUDA supports them. Test actual score+ID order, ties, negative values, +/-zero, partial padded groups. No lower precision silently substituted. CUB full-sort backend is a stronger selection implementation candidate, not a claim of globally optimal top-L.

Separate fit and heldout shapes. Freeze acceptance: heldout stage model median relative error<=10%, max<=20%; heldout composed GPU phase sequence median<=10%,max<=20%. Preserve failed models. Phase calibration is not native-search end-to-end calibration or HBF calibration. If calibration fails, do not publish a revised26% speedup as validated.

Fair tuning: identical candidate kernel families and parameter grid for A-demand,A-cache,B,C; identical recall target, query split, resident/frame/credit limits. Choose kernels/configuration using calibration only; report heldout results. Keep candidate/expansion settings and GPU tile shapes separate. All methods may use distance caching where semantically legal. Candidate L/width changes require closed-loop search, not replay of a fixed path with a fictitious recall.

Final gain attribution: A-cache versus A-demand = compatible compute optimization; B versus A-cache = page-mate navigation; C versus B = training layout. No prediction that trained layout must win. Target HBF remains conditionally modeled until independent physical calibration exists.
