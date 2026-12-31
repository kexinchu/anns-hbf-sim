# CECC on two live CUDA LAION retrieval paths

Query 0 from the archived LAION corpus ran twice on each of four independently initialized simulator instances. Every instance contained the original one million 512-dimensional FP32 vectors at their original 500,000 page addresses. The affected page's first physical sense generated a deterministic corrected-read warning with status 5 and block-health reason 2. The host consumed valid bytes and refreshed the block in both search methods. Table 12 defines the corrected-data status and associated reasons. [OCP HBF v0.7.0, pp. 59–60](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=59)

| Path | Target original page | 4 KiB returns per query | First-query media, off | First-query media, CECC | Second-query media, CECC |
|---|---:|---:|---:|---:|---:|
| Native IVF, 40 probes and 256 candidates | 393575 | 256 | 0.109863 ms | 6.189342 ms | 0.103244 ms |
| Native exact graph, 24 rounds | 293226 | 1,936 | 0.866006 ms | 6.980933 ms | 0.865850 ms |

**The data path.** Each query ran its native candidate selection or graph walk. The simulator returned the actual full-page bytes, the runner checked each SHA-256 before handing the bytes to the CUDA distance kernels, and the endpoint's corpus fallback was disabled. Every graph round matched the resident candidate multiset and beam. All eight ordered Top-10 answers matched the archived order and contained all ten ground-truth IDs. IVF candidate order varied in up to four positions while membership was identical. A common resident first-occurrence order controlled simulation issue order, and both arms used the same resident CUDA waiting intervals. Hardware was an NVIDIA GeForce RTX 4060 Laptop GPU. The table reports simulated page-service time. The measured wall time for setup, all eight queries and trace checks was 87.19 seconds.

**The migration.** The two CECC instances each generated one warning, received one valid-data status 5 and committed one relocation. Each relocation included 256 physical source senses, 256 completed destination programs in page order and one destination erase. The controls recorded zero warnings and zero migrations. The first query had completed the migration before the explicit drain in each case. The next query issued a physical sense on the relocated target and returned the same ordered answer. Across both queries, foreground senses were 487 in either IVF arm and 3,872 in either graph arm. Each pool ended with 1,984 live blocks, 12 free spares and zero reserved spares.

**Scope.** Read-disturb-triggered and retention-triggered maintenance were disabled. The warning is a scripted block-health event. The run tests one query and one corrected physical read per path under this media timing configuration. Population-level ECC and latency estimates would require a calibrated fault distribution and a larger workload.

## Reproduction

The CUDA command uses the local archive, native IVF library, matching CUDA userspace and the pinned simulator built from this workspace. Run from the repository root. A fresh reproduction directory keeps the archived results intact.

```sh
. build/hbf-ftl-audit/laion-cuda-closure/env.sh
.venv/bin/python calibration/laion-cecc/cuda_verify.py \
  build/hbf-ftl-audit/rolling_page_server-cecc-8f10f6df \
  build/laion-ivf build/hbf-ftl-audit/laion-cecc-reproduction
.venv/bin/python calibration/laion-cecc/check_evidence.py \
  build/laion-ivf calibration/laion-cecc
```

The pinned server SHA-256 is `8f10f6dfefc880953a59393b2846d38118d2cfc3314b5132dc7eacf37f194e51`. The CPU-only checker revalidates corpus page hashes, historical page sets, ordered results, page completion times, NAND ledgers, replacement-page sense, and all destination program positions. The compressed records retain original page arrivals, per-round references, beam state, warning delivery and foreground/NAND events. The full trace also counted link traffic during the run. [Recorded metrics](result.json) · [Independent checks](independent.json)
