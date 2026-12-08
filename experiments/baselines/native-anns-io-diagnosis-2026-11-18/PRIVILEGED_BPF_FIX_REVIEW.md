# BPF pointer-condition correction

The user-started `privileged_20261118T231355Z` collector could read SMART but its BPF failed semantic compilation because `$d && ...` applied a logical operator directly to a struct pointer. Both insert and issue predicates now use `(uint64)$d != 0 && ...`.

The corrected script was synchronized to `/home/kexin/native-anns-io-diagnosis-20261118/privileged_collect.py`. SHA256: `6737d9dd9ff13e9ba462a789812e8edff3b04d3b6237c87b3c3641dd4ad91aa5`. Existing root output was not overwritten. A running Python process retains the old loaded BPF string, so replacing the file does not repair that running collector.

A non-root `bpftrace -d` check was attempted on the target kernel. It exited 1 before compilation with `bpftrace currently only supports running as the root user`. No probe was attached and no workload was launched. Preserve `privileged_compile_v2.json`, `.stderr`, and `.bt`; remaining compilation/runtime validity is **not certified** by this attempt.

After the user stops the old collector, the explicit restart command is:

```sh
sudo /usr/bin/python3 /home/kexin/native-anns-io-diagnosis-20261118/privileged_collect.py --duration 1200
```

A separate privileged compile-only check, if desired, is:

```sh
sudo /usr/bin/bpftrace -d /home/kexin/native-anns-io-diagnosis-20261118/privileged_compile_v2.bt
```

No sudo command was executed by this reviewer. Successful restart must be verified through `BPF_ATTACHED_READY` and subsequent event output, rather than assuming the pointer fix resolved every possible verifier/attachment issue.
