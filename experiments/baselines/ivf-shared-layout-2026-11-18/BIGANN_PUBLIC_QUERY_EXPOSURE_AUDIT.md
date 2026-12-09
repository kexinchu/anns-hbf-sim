# Public-query exposure: bounded read-only audit

No remaining public query can presently be defended as historically untouched. The current project's3152 accounted IDs are not a complete historical exposure union. A prior completed full10000-query quality run is directly evidenced below; the arithmetic remainder6848 is therefore not a fresh cohort.

Read-only kexin inspection of `/data/bigann1b-gate/native_50k_quality.py` lines81–94 finds a loop over `range(10000)`, `predictions[i]=search(i,50000)[0]`, comparison against `s.gt[i,:10]`, progress every200, then final output rename and saved `hits`/service arrays. This is actual quality-acquisition code, not merely a10000-row memmap declaration. `gpu-native-50k-quality.log` ends with progress9400/9600/9800/10000 and final `10000 0.9522`; `gpu-native-50k-quality.exit` contains0. Final predictions.npy exists with400128 bytes and quality.npz with160512 bytes, both timestamp2026-11-15 around05:00UTC. Payloads were not opened or reanalyzed.

Current remote source SHA256: `15a5b32cb3fda8730f1e66be1abb7c9d90d10befc46d210f9222a4c6d484f846`.
Log SHA256: `7d7a86336f3657e7a30b8dab44a9f2e48dc3927f32bf14443d8eb45f677f875a`.
Exit SHA256: `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`.

Additional source pointers corroborate older broad use: `service.py` lines60–66 iterates all10000 and reports recall, line75 draws timing permutations from2000..9999. These are source pointers, not separately audited executions. No broad filesystem crawl or new query/GT/candidate computation was performed.

The older acquisition did not provide a source-at-execution hash in the inspected artifacts; the hash above identifies the current source. This limits exact historical reproducibility, but does not justify claiming the remaining public IDs are pristine in the face of the completed full-count log and outputs. Future evaluation can be called newly frozen for a particular method, or retrospectively exposed public evaluation, with that limitation stated. A strict untouched claim needs a different provenance-backed query source or genuinely new acquisition, not reshuffling this public10000.

This is not a reason to forbid further public-benchmark evaluation. Layout-training disjointness and never-previously-queried status are different properties. A predeclared remaining cohort can still evaluate a geometry/bank rule frozen before its layout outcomes are opened, with all query IDs retained and no checkpoint/parameter selection from those outcomes. Such a result supports generalization of that fixed layout on training-disjoint, historically exposed public queries. It does not supply pristine end-to-end quality confirmation for a candidate producer whose operating point was influenced by older public quality results. State that narrower claim and historical use; require a genuinely new query source only for claims that actually need that stronger independence.
