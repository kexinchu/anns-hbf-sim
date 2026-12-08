# Barrier-free threshold feedback experiment

Frozen before new timed runs. Strong baseline: upstream reorder, seed, fused filter/refinement/block-top-k and atomicMin, plus RMM pool (512 MiB initial / 2 GiB maximum) and cached device properties. Query vectors and index resident on RTX 4060. Full search API plus synchronization per batch is timed; build/load and validation excluded.

Intervention: use existing range-split path with smaller candidate capacities (128, 256, 512), single kernel launch, unchanged pair ordering. Each smaller CTA publishes local kth distance and later CTAs consume shared threshold. No new global barriers. This is initially a baseline extension, not a novelty claim. Costs include partial top-k, output volume, merge and empty CTA slots. Finer tiles do not guarantee tighter bounds.

Data: DEEP1M native 96 dimensions padded 128; GIST1M native 960 padded 1024 from ann-benchmarks official HDF5. Same index, selected lists, bits=7, k=10 per dataset. Queries 0:64 calibrate, 64:512 evaluate; no selection from evaluation times. Calibrate nprobe on first 64 only to achieve >=95% recall; candidate must preserve target, disclose differences. Report original and matched probe comparisons if needed. Native dimensions are not artificially expanded into high-dimensional data.

First screen: baseline and tiles 128/256/512 on calibration queries, batches 32/128. Then freeze choice, run 3 independent processes/configuration, 7 timed repetitions, random interleaving. Stable benefit requires >5% end-to-end reduction in each process median for a claimed regime, no recall loss beyond 0.1 percentage points unless independently retuned on calibration. No broad claim from a single dataset. Phase instrumentation and candidate counters must be separate from final timing.

If fine tiling cannot yield net benefit, investigate consumer reread only with an explicit baseline and ablation. Do not reinterpret reduced refinement count as a speedup; retain failures. An unsuccessful tested mechanism does not refute feedback staleness in general.
