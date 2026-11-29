# Immediate media-stage completion marker

The bounded pipeline reference previously required every page to arrive before media_done, but accepted a marker delayed after the last page_done. It now independently records the latest observed page completion and requires the aggregate marker at that exact timestamp. Production scheduling is unchanged.

A real production-source mutation schedules media_done one picosecond later in three layouts: u8-100, u8-128 and f32-768. All executions exit zero and their result answers pass the old reference; the new reference rejects specifically the media completion deadline. The archived old reference and raw mutated traces are retained. This exposes a phase-reporting validation gap, not an observed corruption in the unmodified simulator.

All twelve previously completed bounded matrix traces pass the stricter reference. Six fresh bounded online cases, six exact answer pairs and 32 existing negative checks pass. No fit or timing parameter changes were made. This is our zero-delay aggregate notification model policy, not an OCP deadline or HAVEN measured implementation delay. It still uses observed media completions and does not independently predict NAND timing. Physical calibration and performance readiness remain false.
