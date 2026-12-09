# Native nav50 readiness

The native sampler retained 499,800 public SIFT base vectors with probability 0.5. Native random_device does not expose its seed; the frozen sample-data and sample-ID hashes are in NAV50_MANIFEST.json. This is a competing compatible memory allocation, not a same-seed causal ablation against earlier percentages.

Native build uses R32, L64, alpha1.2, 8 threads on cloudsys02 CPU16-23, and resident RaBitQ8 navigation codes, unchanged from the prior native navigation method. Runtime files total148,231,192 bytes. Compressed deployment archive SHA256: 57fd1665c06afedd30b51390de99967edb46485f66e2cbfc7f257e1b4c25fb3f.

Deployment was verified under the common measurement lock. Home directory: `/home/kec23008/bc-native-closedloop-20261123/runtimes/pipeann/nav50`. NVMe variant prefixes: `/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/{pq,rabitq4,rabitq8}-nav50/index`. These retain the existing shared raw graph and respective resident neighbor codes. No cloudsys01 query was run by deployment. Adapter and active binaries are unchanged.

Only the coordinator runs the agreed T1/T8, L20/L60 anchors. Peak process RSS, including navigation, codes, runtime metadata and scratch space, decides eligibility for512MiB. Runtime file size alone is not RSS evidence. No larger navigation build is planned.
