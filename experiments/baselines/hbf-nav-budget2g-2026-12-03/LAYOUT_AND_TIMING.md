# Layout and timing boundaries

The main serving allocation cap is 2 GiB of physical device allocations, including VMM-resident physical chunks and ordinary CUDA/RMM metadata, codebooks, scratch and raw staging. Logical virtual address reservation is reported separately. No managed-memory migration is used to hide additional device residency. Host-pinned allocations share a 16 GiB cap across every arm.

The verified CUDA VMM minimum is 2 MiB. A resident chunk can therefore cover 512 modeled 4 KiB HBF pages. This is a coarse placement mechanism that preserves the original cuVS search kernel. It does not implement a general fine-grained 4 KiB GPU cache and cannot establish that such a cache is inferior.

Graph, compressed-code and raw-vector payloads are separate logical arrays in the modeled packed layout. Component payload bases must be explicitly declared and page-aligned; serialization headers are metadata, not silently included in some arms and excluded from others. A 4 KiB request that crosses a payload boundary requires every touched page. VQ/codebook/ID metadata traffic cannot be silently treated as free unless it is accounted resident GPU state. The old one-record-per-4KiB layout is a separate control, not the default mapping for these packed arrays.

Explicitly mapped host reads inside a search kernel contribute to that kernel's elapsed time. Nsight Systems can show kernel activity, stream overlap, copies and host gaps, but cannot by itself label part of an active kernel as pure arithmetic versus external-memory waiting. Any fully resident same-kernel diagnostic that exceeds 2 GiB is ineligible for the primary comparison, and subtraction of separate runs is not exact exposed-wait measurement.

Data-ready exact-distance and top-k stages can be timed independently once their operands are available. Complete CPU/PCIe service latency includes selection, page/cache lookup, data supply, query/result transfer, and orchestration. Fixed query-count and memory limits remain in force when staging is chunked.

The HBF link is modeled at 3 TB/s. Sense latency, bank mapping/count, request dependency and buffer state must be stated independently. Frozen access traces support counts and work bounds; they do not automatically supply a causally valid HBF/GPU-overlap endpoint. Do not replace PCIe time by bytes/3TB/s and call the result HBF latency.
