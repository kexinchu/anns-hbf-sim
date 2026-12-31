# SIFT1M vector reads in HBF-ANNS and native SlugLab/MQSim

The comparison replays the first eight *same* query IDs in the frozen 128-query sample. The full-million SIFT corpus, IVF coarse routing and DiskANN graph are fixed. The resulting streams contain 2,038 4 KiB pages in eight IVF frontiers and 6,073 pages in 136 graph frontiers. The driver recomputes each candidate-ID digest, ordered answer and hash of the actual page bytes against the archived workload. Both engines receive the identical sequence of pages with the same barrier after each wave and search frontier. All local responses are compared byte by byte with the original FP32 vectors. Each native completion is checked at runtime for its request ID, LPA, byte count, physical bank, one NAND command and exactly one of each native phase event. Native MQSim supplies timing/metadata. The data comparison takes place on the HBF-ANNS path. [Search workloads](../sift-hbf-service-distribution/README.md) · [Native observer API at the tested revision](https://github.com/SlugLab/HBFSim/blob/696cc8418e2d2375cdfd249ca5833dfd97e1e0f2/src/mqsim_adapter/mqsim_online.cpp)

## Paired service time

Times sum all eight queries, from first offer to last return after staging on the local service, and to modeled adapter completion on native MQSim. Each arm starts fresh; its bank and staging state persist across its eight queries. CPU/GPU distance calculation, real submission and search-index traffic are outside these clocks. No refresh is requested. The six independent observations at 2.720 µs configured NAND sense time are below. The full matrix also includes 5.440 µs.

| Wave width | IVF local ms | IVF native ms | Graph local ms | Graph native ms |
|---:|---:|---:|---:|---:|
| 1 | 6.547068 | 6.696868 | 19.300811 | 19.955878 |
| 8 | 1.235481 | 0.981176 | 3.850697 | 3.131310 |
| 64 | 0.534720 | 0.298776 | 1.694554 | 1.044294 |

With one outstanding read, doubling tR adds exactly 2.720 µs per actual sense in both engines. The local two-slot, fill-order FIFO per bank accounts for 2,032/2,038 IVF senses and 5,985/6,073 graph senses. The native profile senses every request. The independent FIFO oracle agrees in every serial frontier; updating recency on a hit instead would predict 5,983 graph senses. The native wall-time change for every frontier and width also equals the tR change times the sum, over its waves, of the maximum number of reads to a single bank. At width 64 those sums are 83 (IVF) and 291 (graph). The local elapsed-time slopes expressed in equivalent serial senses are 32.018 and 150.642. This difference quantifies the limited agreement under concurrency. [All frontier timings](result.json) · [Independent bank-work audit](audit.py) · [Aggregate and phase measurements](summary.json)

## Which return point is being observed

An additional serial replay of 384 IVF and 128 graph pages timestamps issuance, each physical sense, core completion, foreground completion at HBF, and final delivery. All 506 cold page accesses at 2.720 µs required exactly 2.720 µs of local sensing plus 0.256 µs of core transfer before bank release. The medians were 2.998088 µs to HBF completion, then 0.223162 µs from HBF to delivery. The six bank hits reached HBF completion in 0.022188 µs. Native MQSim returned each single page in 3.286 µs, including its observed 2.740 µs media interval. These endpoints and cache policies should be retained when comparing quoted service times. [Per-page phase audit](endpoints.json) · [Executable check](endpoint_probe.py)

## Profiles and limitations

Both use 4 KiB, 256 pages/block and the same channel = LPA mod 16, bank = floor(LPA/16) mod 16, die 0 mapping. The local service uses the 512 GiB exported, grade-3, one-stack OCP profile, one core link per die, the device bank cache and actual timed HBM write/read staging. The native adapter uses a 1 GiB study span (all selected SIFT addresses fit), x128 channel width, 1,000 MT/s, no HBM cache and a 512 GB/s adapter bandwidth limit. The bandwidth limit added zero time here. This profile matches address stripes, wave widths and sense times; the implementations have different data paths, depth, capacity and interface accounting. The equal-width relative speedups at width 64 are 12.24×/22.41× for local/native IVF and 11.39×/19.11× for graph. Neither is a measured product bandwidth. [OCP v0.7](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/) · [SlugLab design](https://arxiv.org/abs/2609.09800)

MQSim converts 1000/rate to an integral nanosecond time before scaling by the channel width. In the pinned native path a single x8 cold read took 19,414 ns at 250 MT/s, 7,126 ns at both 800 and 1,000 MT/s and 3,030 ns at each of 1,250, 1,600 and 2,000 MT/s. At x128 those three high-rate points are also 3,030 ns. The used x128/1,000 MT/s setting preserves the nonzero 256 ns data-out contribution. The standalone audit checks the integer formula at all 14 width/rate points. [Constructor cast](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/exec/SSD_Device.cpp#L97) · [Data-out transfer formula](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/ssd/ONFI_Channel_NVDDR2.h#L9)

## Reproduction

Run the frozen-result audit from the repository root with Python 3.10 or newer. It reads the archived lossless [IVF page stream](ivf-frontiers.txt.gz), [graph page stream](graph-frontiers.txt.gz), both paired results and their hashes.

```sh
python3 calibration/slug-hbf-anns/audit.py
```

To rerun both engines, prepare the [SIFT1M fixtures](../sift-hbf/README.md) and build the local rolling page server. The saved local SHA-256 is `be03529181fca4778ea147a24798ca031fad12642e846847c2929d36241d9b29`. The donor submodules are MQSim `51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16` and bpftime `ec26daecc8e787fb80fd95dd596a576404a5e36e`. The native build applies the donor patches in its own build directory. The following download steps assume the destination has not already been populated.

```sh
work=build/hbf-ftl-audit/slug-reference
rev=696cc8418e2d2375cdfd249ca5833dfd97e1e0f2
donor="$work/HBFSim-$rev"
mkdir -p "$work"
git clone https://github.com/SlugLab/HBFSim.git "$donor"
git -C "$donor" checkout --detach "$rev"
git -C "$donor" submodule update --init third_party/mqsim third_party/bpftime
cmake -S "$donor" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DHBFSIM_ENABLE_CUDA=OFF -DHBFSIM_ENABLE_MQSIM=ON
cmake --build "$work/build" --target mqsim_online_test hbf_mqsim_bench --parallel 4
ctest --test-dir "$work/build" -R '^mqsim_online$' --output-on-failure
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/slug-hbf-anns/replay.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/slug-hbf-anns/endpoint_probe.py
python3 calibration/slug-hbf-anns/audit.py
```

The dynamic runs were made against a verified donor source archive with SHA-256 `28e665fcfcf7a37bea250c3357cb54f323f591e3049a6ad703266a864bf9f9c3`. The supplementary maintenance build uses a separate donor patch series and timing endpoints. [Native maintenance comparison](../slug-hbf-maintenance/README.md)
