# Skip empty synthetic bank cycles, preserving simulated semantics

Baseline c0f986f. Before this change, BankAdapter restarted after idle by calling BankHbm::step for every intervening 1ns cycle. A one-second idle gap requires approximately one billion empty host-side steps despite no queued/in-flight requests.

BankHbm now exposes advance_idle(next), valid only after initialization, with no resident request, and no backward clock movement. Absolute ACT/PRE/column/data-bus timing gates and open rows are preserved. Activation history expires in the next ordinary step exactly as before. The adapter computes the same rounded next tick arithmetically and checks idle arithmetic overflow. No simulated timing parameter or ordering rule changes.

Validation:
- 200 seeded workloads, eight idle transitions each: fast-forward vs ordinary every-cycle execution matches every ACT/PRE/RD/WR/DONE field exactly (see idle-contract.txt).
- 3400 negative checks: before first step, while requests reside, backward clock.
- Adapter resumes across 1,000,000,000,003ps idle with complete byte accounting and drainage. No host-speed ratio is claimed; the reduced work follows directly from removing the gap-proportional loop.
- replay.cpp compiled against baseline headers (`git show c0f986f:src/...`) and new headers: 100 seeded parent requests, offsets/sizes/read-write mix and variable idle gaps. before.txt and after.txt are byte-identical for every bus and parent completion record. Hashes record the exact source and binaries.
- Four CTests pass: bank_diff (independent bank reference), anns_bank (CPU ANNS main path), bank_adapter_contract, bank_idle_contract. Full-library CI sanitizer coverage now includes bank_idle_contract; CI completion is not claimed.

Important boundary: this synthetic single-PC model has NO refresh, power transitions or other autonomous idle events. The optimization is valid for that model. Adding such events requires revisiting the idle-advance precondition or processing their deadlines; skipping them would be wrong. This does not fill HBM refresh/bank-group gaps or calibrate GPU memory. Hardware calibration and paper reproduction remain false; performance experiments remain closed.
