# Concurrent preread and finite-frame correctness matrix

Three layouts x resident/turnover x (8 jobs,4 slots,QD8)/(32 jobs,32 slots,QD64) x no preparation/serial preread: 24 real executions, 12 paired cases. Seed 20261130, packed-v1 explicit synthetic 47 GB/s. Complete trace/diagnostic/status and input per run retained. No parameter fit or design-performance run.

Full independent pipeline reference passes; cold/preread answers match. All resident single-page cases sense once without preread and zero times after preread. Turnover has more unique pages than the four total cache slots, still senses after preparation and reaches at least two simultaneously pending pages. Forty-eight altered page completion/frame release job identities are rejected. These are trace mutations, not compiled producer mutations. Existing separate cache-prep evidence covers an actual missing-preread producer defect.

Record actual concurrency: all configured job slots are occupied, but pending page peak need not reach QD. In f32 turnover it is four even at QD64; in preread resident f32 it is one. Do not treat QD64 as 64 achieved in-flight pages or infer a unique causal bottleneck from that count alone. The FIFO frame/page pump and stage-link model remain unchanged. This is not a new paper scheduling policy or matched HAVEN hardware profile.

Media completion timing is observed input to the independent pipeline ledger. No proof of real NAND readiness, HBM concurrency, physical energy, or paper curve reproduction. Replay tests/haven_cache_concurrency.py BUILD/haven_online_probe OUTPUT. CI haven-matrix job executes the suite and uploads evidence. Per-run host execution timeout is 180 seconds, separate from modeled timing; failures retain partial output and valid=false.
