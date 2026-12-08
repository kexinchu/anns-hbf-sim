# Independent certificate-wrapper source review

PASS source review of `run_geometry_full1b_audit_certified.py` (coordinator SHA `4d9827cdfb6ae76c8540455e78b1e4bdcd12259b2b8cb756cbb5aa474fdb9280`). No execution and no modifications to the frozen `7db05b21...dda02` auditor or rewrite inputs.

The wrapper hashes only metadata, sources, freezes and the audit summary. Its five physical payload observations are stat calls, not another134GB raw scan. The frozen auditor performs the full output-integrity read. Before/after snapshots include device, inode, size, nanosecond mtime and ctime; equality is checked after auditor returncode0 and all independent audit gates. The certificate binds audit summary, rewrite complete, auditor source, both freezes, wrapper source, before snapshot, final output stats/hashes and the successful wrapper terminal.

Payloads remain read-only. Writes are confined to the fresh wrapper directory plus the auditor's fresh metadata output. AS/CPU/RSS/wall limits, signal-aware finally cleanup, process-group TERM/KILL escalation, atomic failure terminal and no retries preserve incomplete outcomes. The certificate is published only after successful terminal creation. If certificate publication itself fails, consumers must require the certificate; a terminal alone is insufficient.

Nonblocking limitations: the explicit old process-ID absence check can conservatively stop on PID reuse. There is no independent MemAvailable admission check; the address-space/RSS caps protect the attempt, not promise it succeeds. The stat certificate is an immutable trusted-filesystem handoff, not adversarial content authentication, as its own scope correctly states. The native worker must verify current strong stats before/after use and the certificate's bound metadata chain.
