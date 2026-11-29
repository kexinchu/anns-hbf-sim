# External evidence checked 2026-11-29

- OCP HBF v0.7.0 §4.2 Table 2, printed p16: raw 4096 GB/s times 75% AXI efficiency = effective 3072 GB/s. Table 4 SG2 is 1.536 TB/s. §5.1.2.2 printed p32 is 94 GB/s per module, up to 16 modules: 1504 GB/s. The 32 GB/s (2.08333%) discrepancy is unresolved. §4.1 printed p15 uses TiB/s whereas Table 4 uses TB/s. These are not interchangeable units.
  https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/
- RETRIEVE IV.C/Table II, printed p4: the nominal sense time is calibrated to SG2 aggregate throughput; Table II lists 2.72 us, while the prose rounds to 2.7 us. This supports using 2720000 ps as a *model parameter*, not as a measured NAND latency or independent validation of the peak. The authors separately track requested and activated-page bytes. Exact Figure 3 trace/QD/window data are still unavailable here.
  https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf

No new 16B charge is justified by these statements. Both existing service-v2 and payload-v3 semantics are preserved. This increment changes only audit/diagnostic code. No parameter fitting is performed; the new seed is selected before execution and all eight windows are retained. Diagnostic wall-clock time is execution cost, not modeled device latency. Useful bandwidth is requested payload bytes / simulated elapsed ps, converted to decimal GB/s (bytes * 1000 / ps).
