# Explicit serial preread preparation

See ../../docs/HAVEN_CACHE_PREPARATION_ZH.md. Twelve actual complete executions: fixed/packed-v1 stage link x 1/2/3 same-bank pages x cold/preread. Full lifecycle reference, exact result equality, command and sense/hit counts pass. One/two resident pages have no measured sense after preread; three-page FIFO circulation still has three senses. Times are model outputs, not hardware measurements or design performance results.

Twelve default-mode old/new full stdout and diagnostic stderr comparisons match. 21 HAVEN CTests pass. Actual compiled missing-preread mutation exits zero but is rejected; raw source/build/run evidence retained. Initial test using pages 0/1/2 wrongly assumed one bank; its failed verdict and outputs are preserved separately. Corrected pages are 0/2/4, candidate IDs 0/64/128 for u8-128. All tests use slots=1, page_qd=1, bounded frames2. Packed rate is explicit synthetic 47 GB/s.

Preparation excluded from timing/counters by design, and this boundary is recorded in diagnostics. No claim that every preread workload is hot, no changes to paper/OCP calibration or performance gates. Reproduce tests/haven_cache_prep_contract.py BUILD/haven_online_probe OUTPUT and tests/haven_cache_prep_mutation.py BUILD OUTPUT.
