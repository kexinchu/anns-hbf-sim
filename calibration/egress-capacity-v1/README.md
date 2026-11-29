# Independent egress entry/payload limit sensitivity

Three isolated production DeviceDriver constructor mutations: add one entry only,
add64 payload bytes only, or add both. Each executes32 parents of4096B, QD4,
16 initialized pages visited twice, for both link models. All six runs complete
and drain normally; all satisfy interval and causal arbitration checks.

The four single-budget controls match the unmodified archived stdout/stderr
exactly (including complete event digest), and peak remains8. Each budget thus
independently prevents a ninth64B lease on this fixture. The two combined-inflation
runs reach9 leases: the frozen8-slot resource oracle rejects them. A9-slot ledger
then conserves their resource counts, distinguishing overcapacity from corruption.

These are injected implementation faults, NOT proposed capacity tuning. Production
configuration remains8 entries/512B per channel, explicitly an uncalibrated model
choice rather than an OCP mandate. Source variants, build logs, compressed traces,
outputs and result manifest retained. Libraries/binaries omitted; source hashes
retained. Linux CI integrated but not yet verified passing. No hardware calibration
or full-long-stream claim. performance_ready=false.
