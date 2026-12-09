# Ordinary grouping and bank-placement controls

Current scope: reuse frozen full-training baselines and run one authorized bank-refit diagnostic on T. No new full-training joint optimizer or repeated SET fit has been launched.

The authorized T bank-refit diagnostic is now terminal and independently audited. Whole-page permutation, all10M group memberships, exact touched-bank quotas and unchanged untouched slots passed. Its output SHA256 is `9fe19ffffb50ff6e8c45707a83114012bb79c585bb33a26cb426804bbdb50e37`; local aggregate `t_bank_refit_independent_summary.json`. All five controls were replayed on the identical existing GPU batch128 test trace, with no new confirmation queries or bank-based test fitting.

| Frozen control | Test pages/query | Modeled full-page service (us) |
|---|---:|---:|
| PCA + existing bank map | 749.151367 | 20.375354 |
| SET + existing bank map | 759.217773 | 20.846271 |
| Metric + existing bank map | 763.516602 | 20.606396 |
| T inherited bank map | 773.806641 | 21.438573 |
| T refreshed training-only bank map | 773.806641 | 20.983135 |

Ordinary bank refitting recovers 0.455438us relative to inherited T placement, but T remains 0.607781us slower than PCA. Grouping and candidate sets are unchanged by the refit. This closes the specific stale-bank-mapping confound; it does not rule out a stronger shared service-aware optimizer or demonstrate an end-to-end gain.

All paths below are relative to cloudsys01 `/home/kec23008/ivf-shared-layout-2026-11-18/`. Primary training candidates are the unchanged native GPU batch128 trace `t2i/gpu_t2i_train_p256_r1024.npz`, SHA `e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033`.

| Role | Frozen physical map | New fit needed |
|---|---|---|
| Base-only grouping + full-training bank placement | `t2i/base_pca_control/base_local_pca_trainedbank.npy` | No |
| Published SET adaptation + full-training bank placement | `t2i/hyperpage_layouts/set_train32768_frozen_trainedbank.npy` | No |
| Query-conditioned metric grouping + full-training bank placement | Existing frozen query-metric trained-bank map, verified by independent audit | No |
| T1024 grouping with inherited bank labels | `t2i/matched_optimizer_control_v1/T.npy` | No; diagnostic reference |
| T1024 grouping + refreshed full-training bank placement | `t2i/t_bank_refit_v1/T_trainedbank.npy` | One authorized unchanged bank fit |

T1024 is not the sole or strongest full-training grouping competitor. Its test exposure is already disclosed and this refit consumes no new confirmation data. All five maps must be replayed on the identical existing batch128 candidate trace; older batch1 candidate results cannot be substituted. No test-based winner selection or new parameters are allowed in this diagnostic.

## Exact bank routine and leakage boundary

`baseline/bank_one_layout.py`, SHA `22e6f602e587a42ae0b372b36098bc1d2aa26608bc49573a5d054e6a1d27da20`, accepts `--layout`, `--train`, `--output`. It matches the trained-bank branch of `baseline/bank_t2i_train.py`; it does not execute that older script's validation-selected random controls.

The mapper builds each page's training-query membership, visits pages in decreasing query frequency with page-ID ties, and greedily assigns an available bank using the fixed maximum-load/sum-load/count score. It permutes only physical slots belonging to training-touched pages, preserving their per-bank quotas exactly and leaving untouched pages fixed. Whole-page permutation preserves all group memberships and all per-query distinct-page counts. The source reads no validation/test trace. A fresh wrapper binds source, layout and training hashes before/after execution and prevents overwrite. Independent audit reconstructs the physical permutation from all10M records and checks quotas/untouched slots, not merely occupancy.

Historical costs on this same32768-query trace were74.92s for PCA and67.59s for SET bank placement. They are prior observed costs, not promises for T. The new wrapper is `run_t_bank_refit_control.py`; its fresh directory is `t2i/t_bank_refit_v1`.

## Why repeating SET and coloring is not a joint objective

The author implementation is `sources/HyperPage/hyperpage/layout.py` and `refine.py`, commit `6a9a5d538c1854e3670e7871fd1eec07fc9d4da8`. The existing adapter `baseline/hyperpage_ivf.py` supplies candidate-query sets, empty graph adjacency, fixed capacity, seed20261118 and eight passes. The frozen full-training run used33,554,432 incidences and took3620.54s of refinement.

SET scores page connectivity without bank terms. Its candidate pages follow first encounter in record/query incidence order; equal candidate counts use stable sorting, and equal swap gains retain the first candidate/slot. Initial slots sort record IDs within each page. These rules are equivariant to a bijective relabeling of page IDs: bank coloring alone supplies no new signal to grouping. Restarting a call can reset intra-page slot order relative to a continuous run and hence change ties, but that is not bank-aware optimization. Spending two additional SET passes interleaved with coloring would chiefly buy more SET effort and ordinary tie variation, not establish a joint mechanism.

A genuinely informative next comparison needs the same declared bank/service objective and affected-query delta evaluator for bank-only moves, grouping-only moves, ordinary coordinate alternation and conventional best-prefix/FM refinement. Proposal sources, full32768 training exposure, start layout, capacity, freeze-uncovered policy and affected-query work budget must match any compound candidate. Existing query-hypergraph declustering already covers maximum-resource-load objectives; a different bank label does not create novelty.

Finally, global regrouping may cross IVF lists. The prior1B implicit within-cell code/raw address generator cannot serve these layouts unchanged. A physical implementation must charge an explicit vector-to-page/slot map or a compatible code/raw rewrite, alongside descriptors, receiver state and actual refinement. A static map's model win is not end-to-end evidence.
