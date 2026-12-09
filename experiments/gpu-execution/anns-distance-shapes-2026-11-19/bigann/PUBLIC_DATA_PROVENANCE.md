# Public BIGANN/SIFT1B provenance

The official [NeurIPS 2021 Big ANN benchmark page](https://big-ann-benchmarks.com/neurips21.html), Benchmark Datasets table, identifies BIGANN as 128-dimensional uint8 SIFT descriptors with L2 distance, links the 1-billion-point base and 10,000-query files, and lists **CC0** release terms. This is the BIGANN row, not the distinct Turing/DEEP/SSN datasets in adjacent rows.

On the source machine, `/data/bigann1b-gate/run.py` downloads:

- [Public base](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin) into `base.bin` using checked HTTP byte ranges, with its existing official 100-million-row prefix.
- [Public queries](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/query.public.10K.u8bin) into `query.bin`.
- Public BIGANN ground truth into `gt.bin`.

`build_imi.py` reads only `base.bin` for original vectors and assigns original IDs as row indices (`lo + order`). `merge_imi.py` packs those same IDs and vectors into records of uint32 ID plus uint8[128], partitioned by index cell. The new exporter reads only those records and the public query file. No production/user-content input appears in this chain; these IDs identify public benchmark rows, not user identities. Candidate selection and layout are this research experiment's derived artifacts.

Live verification on the source machine:

- The entire official 1,280,008-byte public query download exactly matches local `query.bin`, SHA256 `eca755831fc9a8004e14886df48b81109a8ed3bfc6b632509c93c0460a30d552`.
- Four fixed base rows, 0 / 100,000,000 / 500,000,000 / 999,999,999, were fetched from the official endpoint with validated HTTP206 Content-Range and matched local `base.bin` byte-for-byte. This is a sample check, not a full 128-GB public checksum.
- All 1,024 exported candidate sets independently reproduce the prior exact top10 from CPU integer squared distances. Each query additionally passes 16 decoded-ID-to-original-vector checks, totaling 16,384 checks.

`PUBLIC_DATA_PROVENANCE.json` preserves the exact downloader/layout source contents and hashes, URL checks, and query equality digest. The verification fetched public bytes into memory on the source machine; this reviewer did not transfer candidate vector/ID payload to the local machine. Dataset provenance informs authorization review but does not itself override an approval rejection.
