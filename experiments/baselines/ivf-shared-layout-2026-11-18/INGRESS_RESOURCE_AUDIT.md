# Accelerator ingress and raw-scoring resource audit

The existing fixed64 results combine measured producer components on an RTX 4060 Laptop GPU with a hypothetical HBF service model. They remain legacy conditional estimates. The GPU has no demonstrated HBF endpoint in this evidence. The service model ends at its modeled output and does not establish accelerator acceptance, storage, extraction or scoring at that rate.

The deployment contract already requires ingress buffering, control and completion ordering. This audit makes the unspecified sink choices explicit. A full 4 KiB response alone does not establish that every byte must be written to GDDR. A bounded streaming endpoint can discard unused bytes or deliver loads to a cache/compute path, provided that path, its rate and its state are modeled and supported. The current producer measurements establish none of those hypothetical endpoint implementations.

## Evidence and accounting units

The OCP v0.7.0 interface uses AXI over UCIe, specifies host requests at 64-byte granularity and NAND logical units at 4 KiB, and imposes buffer and command ordering. It does not specify this GPU's receiver implementation. The RTX 4060 Laptop's public NVIDIA table specifies 8 GB GDDR6, a 128-bit memory interface and PCIe Gen 4. The table does not provide a measured sustainable write rate for the actual laptop. A fresh read-only remote NVML query at 2026-11-18 10:28:06 UTC reports 8001 MHz maximum/current memory clocks. Applying NVIDIA’s DDR theoretical-bandwidth convention to that reported clock and 128-bit interface gives 256.032 GB/s. This is an interface calculation, not measured sustained write or ingress throughput. The earlier rounded 256 GB/s examples remain explicitly labeled below.

NVIDIA distinguishes theoretical bandwidth, effective requested read/write bytes, and actual memory transactions. A device-to-device copy exercises both reads and writes; its nominal payload/time cannot be substituted unqualified for an external write-only ingress rate. NVIDIA also documents mapped-memory access through the CPU-GPU interconnect, illustrating that a GPU load can read an external memory object without an obligatory prior full-object GDDR copy. That programming precedent does not validate an HBF connection on this machine.

Sources follow the associated statements.

- [OCP HBF v0.7.0, §§4–6](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf)
- [NVIDIA laptop specifications, RTX 40-series table](https://www.nvidia.com/en-us/geforce/laptops/compare/)
- [NVIDIA CUDA Best Practices, §§9.2 and 10.1](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [NVIDIA CUDA Programming Guide, unified and system memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html)

## Four explicit deployment branches

| Branch | Data path and bytes to charge | Required resource model | Current evidence |
|---|---|---|---|
| A. Full-page GDDR staging | Each returned page is written to a bounded GDDR ingress area. A GPU gather/extraction kernel reads needed sectors and may write compact 132-byte records. Raw distance/top-k consume those records. | HBF response link, GPU ingress endpoint, full-page GDDR writes, gather reads, compact writes, scoring reads and compute. Buffers remain owned until writes and consumers complete. | Full-page HBF service is modeled. The commodity producer is measured. The full-page destination, gather and integrated ingress are unimplemented in the current evidence. |
| B. Streaming extraction | Full pages cross HBF response links into a specified bounded endpoint/L2/SM path. The receiver identifies selected byte ranges and retains or scores them. Unused bytes can be discarded before GDDR. | All response bytes cross and are accepted by that endpoint. Charge selection/address matching, crossing-record assembly, endpoint SRAM/L2 occupancy and drain rate, plus compact GDDR writes if retained there, raw scoring and backpressure. | Ordinary compaction is a valid implementation possibility. This dataset has no measured streaming HBF receiver. Reusing resident-compact-record scoring timings requires charging how those records arrive. |
| C. Selected 64-byte requests | Request the union of needed aligned 64-byte sectors from each sensed page, including crossing records. Return selected sectors to the declared GPU scoring/staging path. | Per-page sense, sector/request issuance, actual selected-response bytes, request metadata, credits, page residency and eviction, GPU ingress/extraction and scoring. | The interface granularity is documented. Address-based sector counting can quantify traffic. Existing full-page timing validation does not certify the changed protocol schedule. |
| D. Near-HBF scoring | Send candidate IDs/query to a near-HBF distance/top-k engine, return scores or final results. | Near-storage arithmetic, state, area/power, command and result traffic and device throughput. | [HAVEN §3.1](https://arxiv.org/html/2603.01175v1) is an architectural precedent. Current GPU producer/scoring measurements do not instantiate its hardware or grant its reduced traffic for free. |

These branches must use the same query results, memory budget and required final output. Different paths can be compared explicitly. A commodity PCIe prototype also needs its actual PCIe traffic and software path charged, while a proposed accelerator-facing UCIe path must state its endpoint assumptions.

## Conservation and completion

For a particular branch, define response bytes D_out, actual GDDR reads D_read and writes D_write, sustained endpoint rate B_in and relevant GDDR service budget B_mem. A necessary raw-stage bound includes

    T_raw >= max(T_NAND_dependency_bound, D_out / B_link,
                 D_out / B_in, (D_read + D_write) / B_mem,
                 T_compute_dependency_bound).

The memory term applies only to bytes that actually traverse GDDR in that branch. A shared read/write budget is an optimistic necessary bound; mixed traffic can have additional losses. The maximum is a lower bound, not a prediction. Measured scoring time may already include its record reads, so the final model must avoid charging those reads twice. Sequential stages are added only when their dependency forces serialization. Streaming stages require a timeline with the shared endpoint, memory and compute resources.

For any bounded receiver, accumulated accepted response bytes A(t) and drained bytes D(t) satisfy

    0 <= A(t) - D(t) <= ingress_capacity.

When the receiver fills, output credits/handshakes must stall upstream work. A page response is complete for GPU scoring only when the declared consumer can access it. The existing 132R retained-record bound covers useful records; ingress queues, in-flight destinations, assembly and metadata are additional allocations. Cross-query producer/raw overlap additionally shares GDDR, SM/cache and endpoint resources. Standalone producer and raw component measurements cannot establish the overlapped makespan.

## Fixed64 full-page consequence

The unchanged means are 18,272.390625 pages and 238.493 us for 6B/R50k, and 10,526.09375 pages and 151.004333 us for 8B/R20k. Multiplying pages by 4096 gives 74,843,712 B and 43,114,880 B per query. Dividing these aggregate means gives required average response rates of approximately 313.819 GB/s and 285.521 GB/s. These are conservation requirements of the existing model, not measured device bandwidth.

Under branch A and an explicitly assumed 256 GB/s GDDR write budget, even write-only ideal service requires at least 292.358 us and 168.418 us. Compared with the legacy HBF output times, the additional necessary floor is at least 53.865 us and 17.413 us. Gather/scoring traffic, fixed ingress latency and imperfect overlap can add further time. If the model claimed completion at its old times while draining at that budget from t=0, at least 13.790 MB and 4.458 MB would still need downstream handling. Real burst arrivals can require more buffering.

These calculations are branch-specific. They do not invalidate the old HBF-side service times, prove an actual GPU write limit, or impose full-page GDDR writes on branches B/C/D. They show why a producer-plus-HBF-output sum needs a declared sink before it can serve as a credible end-to-end estimate. Per-query accounting must precede percentile claims; means of ratios and ratios of means answer different questions.

The independent remote CPU address audit reconstructed all selected 132-byte records, file namespaces and page/sector crossings for the same 64 queries. It found mean selected payloads of 6.6 MB / 2.64 MB and 64-byte sector-union sizes of 9.069293 MB / 3.724526 MB for 6B / 8B. Full-page bytes divided by each query's legacy service time average 312.267 / 284.864 GB/s, with p95 334.148 / 303.859 GB/s. Sector bytes divided by the unchanged legacy time average 40.607 / 25.715 GB/s. The latter is a byte-accounting sensitivity; the changed sector schedule has not been replayed. Remote evidence is under `resident8/custom64_receive_bytes_accounting/`; the audit source SHA-256 is `533f1b3296731c66180dbccda57ba23243bc39ac1ace273238984c43d7d03e17`.

The read-only query and remote arithmetic are archived at `/home/kexin/ivf-shared-layout-2026-11-18/resident8/readonly_memory_interface_metadata.json`, including the exact command, stdout, UTC timestamp, source URLs and formula convention. The command was `nvidia-smi --query-gpu=name,memory.total,clocks.max.memory,clocks.current.memory --format=csv`. It reported NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 8001 MHz maximum and current memory clocks. The derived 256.032 GB/s theoretical interface gives branch-A write-only floors of 292.321710 us / 168.396450 us. No CUDA context, workload or transfer was launched.

## Minimal next measurement, conditional on the selected branch

No GPU experiment was launched for this audit. Source and address accounting should select the branch first.

If branch A is selected, the discriminating remote-only experiment is a bounded full-page staging plus actual selected-record gather/scoring replay on the same GPU and sample. Its destination ownership, working-set size above cache, issued bytes, gathered bytes and completion point must be explicit. Device properties and clocks should accompany it. A store-only microbenchmark can calibrate one optimistic memory limit, but it cannot validate HBF ingress, PCIe/UCIe acceptance or the integrated raw path. Branch B requires an implemented receiver or a hardware budget, and branch C requires the changed sector-response replay; a generic memory benchmark cannot supply either missing contract.
