# HBF + IVF shared layout research

Started 2026-11-18. Active goal requested by user. All experiments, fitting, numerical analysis and tests execute on cloudsys or kexin-server. Local work is limited to source inspection, editing and artifact transfer/viewing.

## Research question

Can a shared physical layout fitted to index structure and training queries reduce exposed HBF waiting for independent IVF queries, after ordinary coalescing, bank striping, async I/O and compatible compression are available to the baseline?

Ordinary fixed-candidate IVF reranking exposes all final addresses together. A later frontier must correspond to unavailable information, a measured producer stage, or an explicit resource limit. Splitting a ready set into artificial rounds cannot establish a dependency benefit. Adaptive probing, progressive scoring and safe refinement must each be compared with their best compatible eager baseline at matched quality.

## Evaluation rules

- Inspect existing large datasets and provenance before choosing experiments. Record corpus size, representation, true vector bytes, page occupancy and index memory.
- Reserve query-content-disjoint training, validation and final test inputs before fitting. Use untouched confirmation inputs for hypotheses selected after viewing final tests.
- Compare original ID order, packed inverted lists, structure-based spatial grouping, training-query co-access packing, capacity-matched bank placement and compatible published methods. Record exact provenance and modifications.
- Fit deployable page and bank mappings on training only. Select configurations on validation only. Test-fitted oracle receives a separate label and contributes only an offline reference.
- Preserve physical capacity, bank capacity, finite buffers, channel contention, outstanding limits and immutable committed senses. Include layout metadata, host caches and code storage in the memory budget. Explicitly budget duplication if introduced.
- Report useful bytes, senses, re-senses, full-miss rounds, bank critical service and end-to-end latency separately. Charge speculative work and controller costs. Preserve result equality for fixed candidates and matched recall for changed algorithms.
- Measure baseline and candidate through normal entry points. Report modeled HBF separately from native remote CPU/GPU/NVMe measurements.
- Quantify oracle recovery using the same baseline, quality and budget. A feasible oracle witness supplies a reference; a global optimum claim needs a certificate.

## System contribution review

Each candidate needs a concrete trigger, causal explanation, mechanism, strongest compatible baseline, independent evidence and applicability boundary. Review whether it changes a system design choice and whether full integration costs preserve gains. OSDI 7/10 is an internal review objective. Negative results close only the tested proposal and inform the next justified candidate.

## Remote execution status

cloudsys01 is reachable; its GPUs belong to another user, so this project uses bounded CPU work there. cloudsys02 provides the measured GPU experiments. kexin-server is reachable through the existing Cursor SSH forward on localhost57004 with HostKeyAlias192.168.50.2; hostname and data paths were verified before experiments. Direct LAN access remains unavailable. All numerical work runs on these remote hosts.
