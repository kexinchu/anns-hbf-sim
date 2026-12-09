# DEEP base-only PCA attribution control

Fixed conventional per-cell PCA was constructed from all10M base vectors, retaining all96 dimensions without eigenvalue weighting. Construction reads no queries. The same deterministic float64 variance/ID-tied recursive partition as the query-layout construction packs ten384B vectors per page; global cross-list tail packing gives exactly1M full pages. No bank fitting was added: all maps keep striped page-to-bank assignment. The older unrotated baseline uses float32/argpartition, so it is not a bit-identical unrotated ablation of this implementation.

Root reviewed the source before launch. Construction completed on cloudsys01 with4 CPU threads in72.871s. Both existing1024-query validation traces were evaluated, source/map/validation hashes were frozen, and then both existing1024-query test traces were read. No parameters or variants were retuned. Original frozen learner `local_eig_geometry` remains the learner comparison; `query_metric` did not win the earlier validation selection and remains an attribution ablation.

Primary results are full4096B output, cold all-ready HBF service model, tR2.72us,256 banks,16 channels,2 slots/bank,24,000B/us/channel,32 outstanding/channel. They are not measured end-to-end times.

| Test configuration | Base PCA senses / service µs | Frozen query-eigenbasis senses / service µs | Base PCA saving µs, paired bootstrap95% |
|---|---:|---:|---:|
| PQ12/R512 |349.713867 /13.428052|360.847656 /13.631573|.203521 [.049833,.364042]|
| PQ24/R64 |55.083984 /6.163302|56.190430 /6.158677|−.004625 [−.107202,.098657]|

On validation, base PCA vs frozen learner costs13.360198 vs13.620188us for PQ12, and6.120167 vs6.179115us for PQ24. Neither test changes the frozen comparison or representation configuration.

Against original unrotated geometry, test PCA saves.452406us for PQ12 (CI[.302864,.599293]) and.065594us for PQ24 (CI[−.032191,.165074]). Against query metric it saves.300812us (CI[.148777,.457694]) and.073073us (CI[−.028191,.179015]). Thus the earlier learned-layout advantage over ordinary structure is not supported after the conventional PCA control. PQ24's tiny learner mean advantage is statistically unresolved.

The unchanged shared oracle witness/lower bound remain valid for the same fixed CPU traces. Relative to PCA, PQ12 learner has no positive recovery; PQ24 point recovery is.141323%–.157877%, with no established positive statistical advantage. This oracle interval is not a confidence interval. No claim of optimal conventional layout follows.

Source hash `base_pca_deep.py`: `72aae17b9cd0c3ecc684c2bc6eb384baf7c7b17ba78b8ec7dbbf4a8ae5ba0aa8`.
Evaluator hash: `15ee01052b00d48ba4a74ef5e8bfcded6299b0592550824945fed48552e53e79`.
Map file hash: `9388f762726cf208147e0eaef3f17a6cbc15b5161221028974c82b23a47d7a9b`.
Terminal source, map and validation-artifact hashes all match the pre-test freeze. The freeze's `test_read=false` records its historical state; completed evaluation is marked separately.

Remote artifacts: cloudsys01 `/home/kec23008/ivf-shared-layout-2026-11-18/deep_base_pca_control/{manifest,frozen_selection,attribution_summary}.json`. Local mirrors include `deep_base_pca_attribution_summary.json` and the two sources. All numerical computation ran remotely; no confirmation queries or original files were modified.
