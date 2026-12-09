# IVF-PQ32 low-recall audit: existing remedy, not novelty

All observations below use calibration queries only, the real32M raw squared-L2 ground truth and original query bytes. They do not establish independent-test quality.

The official65,536-list PQ32 control yielded recall0.11308594 at nprobe256 and0.13613281 at2048/8192. CPU recomputation confirmed exact reranking: the retained candidate GT coverage equals final recall, and exported candidate distances/top10 agree with independent raw-vector FP64 calculations. The official API modifies extend indexes in place; global IDs and query offsets were checked.

For calibration rows4096:4128, GT nearest-center labels were independently computed and then verified against actual official list_indices:320/320 memberships match. GT coarse coverage is21.875% at256 probes,76.25% at2048,91.5625% at4096 and98.4375% at8192. Thus256 probes genuinely under-probe, but increasing probes alone does not repair the remaining loss. At2048 versus8192, candidate sets overlap about2039/2048 per query, although array order and some candidates change; this is not a completely ignored nprobe setting.

Official transform fresh codes exactly equal stored unpacked codes for1289 exported vectors. The rotation matrix is exactly identity. Independently decoding centroid plus residual PQ codebook reproduces official approximate squared-L2 scores within3.26e-7. This excludes the tested ID, rotation, code-layout and scoring-formula bugs.

The relevant distortion is substantial: on the audited32 queries, GT-vector reconstruction squared error has median0.143, versus0.441 among sampled returned candidates. Original vector squared norms are approximately1; reconstructed-vector squared norms have median0.498 across the exported sample. Only14.0625% of GT reconstructed scores are below the returned top2048 threshold. Within the selected candidates, approximate/exact score correlation has median about0.106, with approximate score standard deviation about0.21–0.22 times the exact score deviation. Those correlations are selection-conditioned, not full-corpus PQ fidelity estimates.

Euclidean reconstruction scoring contains ||xhat||². A compressed candidate whose reconstructed norm shrinks can receive an artificially favorable score. These measurements support norm distortion as an important mechanism in this configuration; they do not prove all error is caused by norm bias or that any remedy already meets recall.

## Existing official remedy to evaluate

The installed official cuVS26.10 IVF-PQ API accepts metric='inner_product'. Official ivf_pq_search.cuh sets the coarse center norm factor to0 for IP and dispatches the inner-product similarity kernel, rather than Euclidean reconstruction scoring. This removes the explicit reconstructed-norm term from candidate ranking. Official ivf_pq_build.cuh maps IP coarse clustering to L2Expanded, with ordinary residual encoding; this is a supported existing path, not a new algorithm.

Build a separately identified official IP/PQ32 index, generate candidates using its native ranking, then rerank the original raw vectors by the unchanged squared-L2 metric and evaluate against the unchanged L2 GT. Original norms are close to, but not exactly, one: IP is not declared mathematically equivalent to raw L2. The same recall gate must actually pass. All build, search workspace, IDs, staging, reranking and memory costs remain accounted. Higher-rate PQ is another necessary existing control. Neither IP-plus-L2-rerank nor ordinary norm correction should be presented as novelty.

A distinct diagnostic-only API bug was found when exporting non-contiguous centers: DeviceTensorView's CAI strides exposed element strides as bytes. The official contiguous centers_padded.copy_to_host path resolved export. Official search outputs were independently checked; the export issue is not evidence that the original search scores are corrupted.

Artifacts on cloudsys01: project ivfpq32m/{interface-probe-001,decode-export-001,diag-n65536-p2048-r2048-001,diag-n65536-p8192-r2048-001}. Independent JSON audits, decoded samples and selected-score CSV/SVG are retained there.
