# SIFT1M queries sharing one OCP whole-block refresh service

Each arm offers sixteen searches to one persistent, 64-frame EventLab service. The first sixteen IDs of the previously frozen 128-query sample arrive every 250 ns starting at zero, alternating graph and IVF. Each graph frontier depends on distances calculated from the preceding frontier's actual returned bytes. The service advances through native tagged `OFFER` and `POLL` requests from different queries. Both arms use the same inputs, arrival times and search implementations. [Full-corpus reference](../sift-hbf-ocp-distribution/README.md) · [SIFT algorithms](../sift-hbf/replay.py) · [Arrival driver](replay.py)

The clean arm has zero refreshes. The stress arm injects one corrected-read indication on the first physical sense of the graph index's entry page, global page 15,467. Its response (0x5/2) reaches graph query 7,988 at 2.976605 µs. At that instant 63 requests for IVF query 4,367 have been issued to the device and have yet to complete. The refresh starts at 17.897631 µs after in-flight requests on the affected die drain. It erases one NAND block, writes all 256 original exported DLUs of block 107 and commits at 21.326103183 ms. Both arms use a product read-limit parameter of one million senses, above the workload's observed maximum. The sole pressure event is the explicit injection. [Native pressure ledger](dual-cecc-events.gz)

| Arrival to last page return | Control | One corrected read |
|---|---:|---:|
| IVF median, eight queries | 0.255433 ms | 21.362255 ms |
| Graph median, eight queries | 1.804914 ms | 22.708447 ms |
| Last return from time zero | 1.839078 ms | 22.742604 ms |
| Peak distinct queries between native issue and completion | 3 | 8 |

Across the two arms, all 144 phase frontiers agree with the independently calculated reference, including all 8,392 page records (34,373,632 bytes per arm) and the ordered top ten of each query. Official exact top-ten hits total 48/80 for IVF and 59/80 for graph. Both runs finish draining at the last return. The table measures the configured external arrival to the final native page return. Query routing, graph metadata traversal, distance calculations and ranking execute causally in Python with zero elapsed time on the simulated clock. The geometry is 16 channels, one die per channel, 16 banks per die, one HBM stack and 1 MiB per NAND block. The selected physical timings are 2.72 µs per sense, 75 µs per program and 2 ms per erase. These sixteen constructed arrivals and one deliberately injected warning quantify this replay; production error frequency and tail latency require their own observations. [Per-query results](result.json) · [Control page timestamps and digests](dual-control-pages.tsv.gz) · [Pressure page timestamps and digests](dual-cecc-pages.tsv.gz)

Both processes used the same native binary, SHA256 `efcd83778fca16cfce215c3060127955dbd7c192c55cddb5b2990a579c60d786`. The search source digest is `0e1f92ca9b579a948b7e9ab1324741793455f53dae7fc1e4e2407d5d039eb0cb` and the arrival-driver digest is `84edb3be988e4c70d0b4428cd66871c9f0dd5cc2474bf537caf89f6a31bfb15a`. Both arm reports pin the SIFT fvecs/ivecs, graph store, host mirror and independent reference archive. The checker reconstructs each query's offer, returned-page times, sizes and digests from both ledgers.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 calibration/sift-hbf-ocp-arrivals/replay.py control
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 calibration/sift-hbf-ocp-arrivals/replay.py cecc
python3 calibration/sift-hbf-ocp-arrivals/check.py
```

The generator reads the prepared input and canonical full mirror described by the earlier SIFT study. The checker needs Python's standard library and the archived arm results and ledgers. [Input image format and checksum](../sift-hbf-ocp-distribution/image.json) · [Checker](check.py)
