# HBF hardware facts audit

2026-11-18. This audit checks public documents and existing replay parameters. It does not identify or measure a deployed HBF product. `hardware_facts.json` is the machine-readable ledger.

## Confirmed facts and their limits

[OCP v0.7.0](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf), dated 2026-08-03, specifies 4 KiB NAND pages, 64 B host read units, two 4 KiB buffers per bank, ordered same-bank senses, configurable topology and outstanding limits, and optional host-managed scratchpad. §5.3 starts a miss's sense after that bank's prior read is done. §5.9.2.1 NCBB locates the bank-associated buffers in the **Base die**. §4.6 exposes mapping information. §4.2 makes multiple AXI ports virtual subdivisions, not extra physical UCIe links. §11.2.1 calls for parallel UCIe channels for peak performance.

| Grade | Raw GB/s/module | System GB/s/module (§5.1.2) | Maximum modules | Table 4 total GB/s | Module product GB/s |
|---|---:|---:|---:|---:|---:|
| 1 | 64 | 48 | 8 | 384 | 384 |
| 2 | 128 | 94 | 16 | 1536 | 1504 |
| 3 | 256 | 188 | 16 | 3072 | 3008 |

The latter two totals disagree within v0.7. §4.6's example uses 16 banks/die and four dies; Table 3 labels 16 banks/channel. §5.7 requests geometry from configuration. These examples do not establish one universal bank count. No universal numerical NAND read latency, exact random-read overlap contract, or realtime buffer-tag/pin interface was located.

The source locations are pp16, 22–23, 29–37, 56–58, 63, 69–71, and 115. Numerical limits above are specification values, not measured sustainable ANNS rates.

## Traditional SSD and FLINT are distinct comparison points

[Micron's NAND datasheet](https://www.mouser.com/datasheet/2/671/micron_technology_micts02805-1-1759154.pdf), Rev. E 3/10, describes data and cache registers (p19). Its READ PAGE CACHE RANDOM command reads the next page while outputting the preceding page (pp83–84), subject to command and LUN restrictions. Multi-plane cache reads also exist (pp79–80). Thus local buffers and sensing/output overlap predate HBF. This does not prove identical organization or cache retention semantics in every SSD.

[The 2020 commercial HMB study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7051071/) distinguishes controller DRAM uses: read data, write data and address translation. Its tested DRAM-less SSDs predominantly used HMB for mapping. Therefore “SSD has a large global data cache” is not a valid universal premise. Device DRAM capacity alone does not determine user-data read-cache capacity. Host page cache is another separately budgeted resource.

[FLINT §2, §4.1, §5 Table 2](https://arxiv.org/html/2608.25062) models 16 dies with 32 planes each and a 2 µs SLC read. Its page/cache buffers are NAND-plane peripheral latches. A burst senses the same block/page coordinate across planes, with the next burst sensed while the previous drains. Its 512-plane, 2 MB burst and 1 TB/s/stack design point is a paper configuration. It is not interchangeable with OCP's Base-die per-bank buffers, and does not establish perfect overlap for arbitrary ANNS random reads.

## Audit of historical local models

| Local parameter | Classification | Required correction in interpretation |
|---|---|---|
| 256 banks total | Model assumption | Not a register-verified physical topology |
| 16 service channels | Model abstraction | Name the layer: AXI, UCIe, core channel or synthetic service queue |
| 24 GB/s per service channel | Model assumption with compatible aggregate interpretation | Two such budgets can subdivide a grade-1 48 GB/s module. Sixteen independent UCIe modules at 24 GB/s are not the grade-1 specification |
| 384 GB/s aggregate | Matches grade-1 interface total numerically | Matching one total does not validate bank supply, arbitration or topology |
| 12 µs sense | Uncalibrated sensitivity point | Not an OCP constant or a physical measurement |
| 2.72 µs sense | Uncalibrated replay point | Same limitation |
| Two 4 KiB bank slots | Spec-compatible capacity | Location, replacement and protected in-transfer behavior still need a precise model |
| 4 KiB / 24 GB/s = 0.1707 µs | Arithmetic serialization time | Excludes sense, protocol, queueing, controller and return-path delay; not cache-hit latency |

Inspected files: `hbf-anns-gate1-2026-11-12/model_audit.py` uses 64/256/1024 banks, 5/12/20 µs, 16 service channels and 24,000 B/µs each. `hnsw-layout-generalization/replay.py` defaults to 256 banks, 16 service channels, 2.72 µs, 24,000 B/µs and two slots. These are legitimate conditional models when labeled, but not evidence of a particular HBF chip.

A synthetic topology can be retained for attribution. Define, for example, 16 service queues grouped into eight 48 GB/s output modules, or explicitly say the model has 16 independently capped 24 GB/s queues. Do not claim these organizations are equivalent for per-bank timing, queue arbitration or skew. Product geometry is needed to map a page to physical resources. Bank balancing may improve an artificial model and have a different effect on the physical hierarchy.

## Required timing branches

Use two named sensitivity branches until a vendor timing contract is obtained.

- **Strict prior-read-done branch.** Next same-bank cold sense waits until the preceding requested read's modeled transfer completes. This is a conservative interpretation, not proof that every implementation waits for a full 4 KiB drain.
- **Overlap branch.** Ordered senses can overlap an earlier transfer when a free slot is available. Protect the slot currently supplying transfer; forbid overlapping senses in a serial bank. This is an explicitly optimistic architectural assumption.

Across different banks, allow overlap subject to the selected core-channel and UCIe arbitration graph. Neither branch may create extra aggregate bandwidth by counting virtual ports as physical modules. Burst grouping must not manufacture reads to unrelated pages without charging the extra senses and bytes.

A buffer hit saves a sense only if the requested bytes are still accessible. Copying bytes to HBM removes their dependence on the device slot. GPU compute after that copy cannot be counted as device-buffer occupancy. A speculative future same-page use remains prediction, not a known consumer.

## What can be inferred before hardware is available

For a specified model, resource demand gives conditional throughput bounds. Under equal independent bank intervals τ, a cold stream that outputs x bytes per sense across N balanced, continuously ready banks has output rate at most min(B_link, Nx/τ). Real skew replaces the balanced bank term with the bottleneck bank's demand constraint. Protocol, shared core resources and algorithmic readiness can reduce it further. Cache hits belong to a separate path. This relation is a derived bound, not an observation.

Consequently, a sense operation does not automatically reduce link throughput. With sufficient independent ready work, supply and drain can overlap. Conversely, full link utilization can be obtained by moving bytes that ANNS never uses. Track useful bytes, transferred bytes and senses separately.

Before any hardware throughput claim, obtain a product configuration/register dump and measure (1) single-bank cold-read initiation interval and distribution, (2) same-bank hit and miss sequences with two versus three pages, (3) cross-bank and cross-core-channel scaling, (4) legal sense/drain overlap, (5) outstanding limits and arbitration, and (6) cache/scratchpad capacities and transfer costs. None of these runtime measurements is supplied by the specification alone.

Current decision: proceed with **conditional, explicitly parameterized trace attribution**. Hardware saturation, physical GPU–HBF throughput and controller necessity remain unverified. No controller modification is justified by these facts alone.
