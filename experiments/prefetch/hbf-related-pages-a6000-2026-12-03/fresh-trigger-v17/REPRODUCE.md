# Reproduction

Use a fresh directory on the same server with the same simulator libraries and graph/vector paths recorded in provenance.json. Copy only source/config/scripts plus the existing remote queries and GT. GPU1 UUID is enforced by guard.py; do not overwrite accepted outputs.

```
bash build_final.sh
python3 run_final.py >run.log 2>&1
python3 audit_search.py smoke smoke-b8
python3 analyze.py
python3 diagnose_tail.py
python3 collect_provenance.py
```

The original run_v17.py includes the historical switch from DMA notification to mapped notification. build_final.sh/run_final.py reproduce the final implementation directly. dma-notification-diagnostic is a preserved preliminary implementation, excluded from formal comparison.

Prerequisites are the original /tmp/anns-cagra-closure-20261202 build, /dev/shm/hbf-batch8-v11-20261204/hbf_device.o, CUDA, Faiss headers, NumPy, original graph/vector data. This is not a standalone packaged simulator distribution.
