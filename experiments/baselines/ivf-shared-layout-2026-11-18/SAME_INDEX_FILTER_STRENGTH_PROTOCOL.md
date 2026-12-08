# Same-index filter-strength experiment

This experiment follows the user's request to test bottleneck-dependent filtering, not to resume the full7B build or earlier layout engineering. All numerical execution is remote on cloudsys/kexin-server. Local work is source/document preparation and compact-result inspection only.

## Frozen question and first matrix

Can less approximate-distance work, compensated by more raw candidates, pass the same quality gate and reduce conditional latency under some HBF resource conditions? Use the existing original full1B PQ8x6 index, original317 ordered routes and frozen uniform64 development membership. No second index, retraining, route change or layout switch.

Depth4 uses subspaces{0,1,4,5}; depth6 uses{0,1,2,4,5,6}; depth8 usesall8. Accumulate selected terms in ascending original order. Both IMI halves remain represented. Depth8 must reproduce historical fullscore hashes and R50k candidates. Partial scores are empirical ranking proxies, not safe lower bounds on raw-vector distance or ADSampling with its mathematical guarantees.

Cross depths with R=20k/50k/100k. All nine arms retain the same complete6GB packed index, full8-subspace LUT, fixedRmax100k staging and same preallocated arena. Prefer query-independent maxN capacity from index counts, provided the same GPU budget fits. Never resize an arena using per-arm R or reselect membership after a failure. Preflight all64 N>=100k; fail rather than reduce R silently.

The first64 are exploratory, previously exposed queries. Same declared point gate: strict mean recall>=.95 and fraction query recall>=.9 >=.90. Exact integerL2 and original-ID ties, with distance-threshold recall also reported. If partialdepths fail evenR100k, report failure for this family; do not relax recall to create a crossover.

## Measurement and independent audit

Data agent owns one GPU runner after root review. Baseline agent owns independent raw-quality and HBF audit. Model agent independently reviews semantics, memory and comparisons. GPU access must be exclusive, old sources unchanged, source/input hashes recorded, finite resources/time and fresh output paths used. Do not rerun failures without diagnosing and retaining the failed output.

Report three uninstrumented wall repeats plus separate CUDA-event diagnostics for setup/LUT, ADC and selection. Record allpasses and explicit query/config order. Warmup/precompilation is separate. Scores/candidates copy and CPU checks are outside measurements; no total of isolated phases is called E2E. Fixeddepth8 uses the originalFULL kernel as a strong control; partialkernels should not receive artificial advantages from a weaker eight-term implementation.

Each actual selected set is checked against its GPUscore total order. Independent CPU decoding/LUT/ascendingFP32 scores on eight predeclared N-quantile samples; all64 depth8 hashes and referencecandidates checked. Independent quality pass unions actualpositions acrossall9arms within the SAME raw address namespace, reads each page once perquery, reconstructs132B crossingrecords and produces actualtop10 IDs/distances and recall perarm. HBF page masks/counts correspond to those actualsets.

Nsight/CUPTI tools exist on cloud01/02; kexin common locations/PATH lackncu/nsys. Allthree report RmProfilingAdminOnly1; kexin sudo-n-l requirespassword. No driver setting, permission or clock changes authorized/performed by this protocol. Actual DRAM bytes/ALU utilization remain unmeasured unless a legitimate profiling route becomes available. Depth reduces arithmetic terms, not necessarily cachelines fetched from a six-byte packed record.

## Comparators and mechanism gate

Compare every quality-qualified fixed arm, then ordinary route-size(N-only) adaptive selection. Any score-gap policy must charge its common preliminary scan/statistics and continuation/recomputation. No groundtruth or fullscore feature is available for free. Policy fitting uses training/calibration data and freezes before independent test; resampling/LOO on64 is at most exploratory and cannot replace finalholdout. No jointlyresident6B/8B switching is allowed.

Adaptive benefit must exceed bestfixed at identicalquality andmemory, and beat ordinary adaptation with the same information and actions. Resource-aware armselection alone is not novelty. A proposed mechanism must identify what information or execution cost changes the best attainable tradeoff; if a lookup/table of ordinary policies does the same work, classify it as baseline engineering.

HBF service remains a finite eventmodel. Separate sense latency, channelbandwidth and resourceconstraints; use serialcandidateproducer+rawservice only where dependency requires it. Routing/frontend/rawGPU/receiver andloadedqueueing exclusions remain explicit. No sustainedQPS or actualHBF E2E claim follows from this firstmatrix.

Status: source preparation and independent review; no nine-arm experiment has started at this checkpoint.
