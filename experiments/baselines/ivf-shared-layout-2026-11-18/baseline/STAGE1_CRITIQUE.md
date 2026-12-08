# Stage 1 independent baseline review

Current evidence does not support an OSDI 7/10 design. DEEP10M experiments run on cloudsys01; analytical tests and BIGANN1B ceiling analysis also run on kexin-server through the user tunnel. No local experiment execution.

## Supported observations

Independent CPU-produced test demands use fixed IVF4096/PQ12, nprobe64, 512 rerank candidates. Natural layout takes 19.2200 us modeled HBF service, IVF packed14.7729, radial14.3573, recursive geometry13.8805, sparse trained coaccess15.1982. Query-covariance geometry from the design agent takes13.6316. All figures use256 banks,16 channels,2.72us sense,24GB/s/channel and full4KiB outputs. Query training improves page count modestly beyond a simple structural partition.

PQ24 reduces the quality-matched rerank requirement to64 while adding120MB code payload across10M vectors. On the CPU-produced test queries, recursive geometry takes6.22890us, query-derived geometry6.15868us. On actual GPU-produced validation candidate IDs the ordering reverses:6.15986us geometry vs6.17928us query-derived geometry, despite the latter fewer pages. Thus the proposed gain needs further evidence before implementation investment.

Train-only bank mapping originally had an unseen-page filler bug. Those outputs are retained as diagnostics and excluded. Corrected mapping permutes only slots previously occupied by training-touched pages, preserves all untouched vector physical addresses exactly and per-bank occupancy. Independent assertions passed. Corrected validation map still worsens geometry14.6825 vs13.8393 and local-eigenvector geometry14.4276 vs13.6202. The selected mapping remains normal physical striping. Sparse coaccess benefits from corrected banks but remains behind recursive geometry.

## Oracle interpretation

A test-fit shared layout is a feasible offline witness. Private-query page packing and resource floors relax shared constraints and are lower bounds. The difference between an online method and the witness gives one bound on recovered gain; it cannot establish the actual optimum. Shared page composition, bank placement, output size and candidate sets must match across comparisons.

Standard fixed-rerank IVF exposes every selected address together. Artificial rank chunks introduce avoidable barriers. A remote analytical check with1024 balanced pages gives13.6427us all-ready versus185.0027us with16-page barriers. Learning subsequent-frontier hits needs an actual adaptive search dependency or progressive precision decision.

Current layout screen packs ten384B vectors per4KiB page. A512B padded-record implementation packs eight. These are distinct physical layouts and capacity/traffic configurations. The compact model includes no ID payload in the page; ID-to-address metadata, lookup cost, update cost and full server budget require explicit accounting.

## Meaningful remaining question

The10M corpus and higher precision codes fit available HBM. A billion-scale workload under8GB HBM makes representation placement consequential. Existing BIGANN1B has4B residual PQ codes (~4GB) and128B raw vectors with4B IDs in two SSD partitions. Read-only routing over128 fixed existing public queries at317 probes visits mean2.1177M vectors. Dense list streaming8B/16B/32B codes activates17.63/34.55/68.43MB per query. Existing50k rerank demand averages15,960.86 pages (~65.38MB) across10k earlier queries. These distinct samples supply an approximate traffic ceiling only; matched-query analysis and quality are required.

Higher-precision16B streamed codes have at most roughly1.89x byte reduction before residual raw fetches, link contention and decode/score work.32B dense streaming already uses comparable or greater bytes. The next discriminating experiment is a small train/validation-only residual-code quality sweep on selected IMI cells, measuring how much precision is needed to reduce rerank while charging both code and raw page fetches. Full billion-code rebuild is premature. The strongest competing implementation is resident4B shortlisting plus selective higher-precision code fetch, as well as ordinary contiguous list streaming and asynchronous rerank.
