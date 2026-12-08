# Actual GPU candidate replay: frozen bank maps across batches

The bank maps learned for individual queries improve B1, but their benefit does not transfer uniformly to B128. After including the measured native GPU producer, the incremental packing benefit is only **0.035%–0.452%** of the conditional serial two-phase estimate. Against the stronger observed geometry control, the upper end is 0.404%. These are not measured end-to-end improvements.

All 12 new cases use the actual independent GPU test candidate outputs, frozen training-only bank maps, and the existing cold full-page batch model. Candidate hashes match the prior striped-layout runs. For each bank permutation, page membership, batch-union sense counts, bytes and uncoalesced page counts match its striped version exactly. Thus its timing difference is bank placement, not fewer requested pages.

## HBF model service

All values below are microseconds **per batch**. G denotes ordinary geometric packing; M denotes query-metric packing. Bank maps were trained using 32768 queries at p256/R1024, so the other operating point and larger batches are transfer cases.

| Operating point | B | G stripe | G trained bank | M stripe | M trained bank |
|---|---:|---:|---:|---:|---:|
| p256/R1024 |1|21.915|20.919|21.613|20.606|
| p256/R1024 |32|330.446|328.551|327.197|321.556|
| p256/R1024 |128|1150.397|1152.980|1122.961|1128.887|
| p128/R2048 |1|32.739|31.783|32.084|31.046|
| p128/R2048 |32|577.447|568.579|558.381|556.243|
| p128/R2048 |128|2007.181|2014.611|1971.665|1945.132|

At B128, trained geometry banks lose to geometry striping at both operating points. For p256/R1024, trained metric banks also lose to metric striping. Frozen choices are retained; no selection is changed after seeing these tests. The larger-batch results cannot be described as a uniform bank-learning improvement.

## Separate bank and packing gains

Positive values mean saved model service; negative values mean regression. Packing gain here compares M+trained-bank with G+trained-bank, thereby granting the same bank-learning method to the structural baseline.

| Operating point | B | Bank gain on G,us | Bank gain on M,us | Packing gain over G+bank,us |
|---|---:|---:|---:|---:|
| p256/R1024 |1|0.996|1.007|0.313|
| p256/R1024 |32|1.895|5.641|6.995|
| p256/R1024 |128|-2.583|-5.925|24.093|
| p128/R2048 |1|0.957|1.038|0.737|
| p128/R2048 |32|8.868|2.138|12.336|
| p128/R2048 |128|-7.429|26.533|69.479|

## Conditional producer-plus-HBF estimate

Producer time is the median of three repetition-level mean batch times from the same test-query GPU profiles. It includes the host-query/ID roundtrip already; **no PCIe term is added**. The estimate P+H models serial candidate production followed by the cold HBF service stage. It excludes raw refinement, controller/address-map runtime and overlap, and is therefore not an integrated end-to-end measurement.

| Operating point | B | Native producer,us/batch | Incremental packing phase saving | Total package vs G stripe |
|---|---:|---:|---:|---:|
| p256/R1024 |1|866.829|0.0352%|0.1472%|
| p256/R1024 |32|5443.874|0.1212%|0.1540%|
| p256/R1024 |128|21486.879|0.1064%|0.0950%|
| p128/R2048 |1|1196.744|0.0600%|0.1378%|
| p128/R2048 |32|3522.437|0.3015%|0.5172%|
| p128/R2048 |128|13353.222|0.4521%|0.4040%|

At B128 the fixed trained-bank reference is weaker than striping. A conservative comparison against the stronger observed geometry control reduces the incremental percentages to 0.0950% and 0.4040%, respectively. This is a reporting reference, not a newly test-selected deployment policy. For B1/B32 the trained-bank reference is already the stronger geometry control.

The model has 256 banks, 16 channels, tR 2.72 us, 24000 bytes/us/channel, two slots and 32 outstanding requests **per channel**. It coalesces pages across all ready queries in each batch. Each T2I vector occupies 800 raw bytes, five vectors fit in 4 KiB, and full pages are charged. B128 has only eight test batches; retain all per-batch observations rather than presenting tiny differences as precise population estimates.

Remote evidence under `/home/kec23008/ivf-shared-layout-2026-11-18/t2i`: `batch_replay_banks/*.json`, original `batch_replay/*.json`, `gpu_t2i_test_*_profile.json`, and `conditional_phase_bank_summary.json`. Source mirrors are `baseline/replay_t2i_frozen_banks.py` and `baseline/summarize_t2i_bank_phases.py`. The system-design judgment remains unchanged: this is a small downstream improvement with an important batch-transfer boundary, not yet a new end-to-end design result.
