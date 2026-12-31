# Local experiment payloads

`experiments/*/results/` now tracks small provenance files: `run.json`, summaries, CSV/TXT clocks, frozen source snapshots and other files that GitHub can store.

Bulky arrays, indexes, traces and compiled objects stay on the machine that produced them. Git ignores those extensions. Their path, size and SHA-256 are listed in [experiment-raw-local.jsonl](experiment-raw-local.jsonl).

A fresh clone can read the recorded commands and summaries. It cannot replay a run that needs a listed payload unless that file is restored and matches the hash.

Regenerate the manifest from the repository root:

```sh
python3 scripts/curation/manifest_local_results.py
```

Do not move or delete the listed files without updating this manifest and the experiment README that cites them.
