#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -f CHECKED
# Correctness stress only: tiny score batches deliberately expose noisier early maxima.
TEST_BATCH=4 python3 guard.py ./cosim_hbxim 1 80 81 6 7 stress-expiry >stress-expiry.log 2>&1
python3 audit_search.py stress-expiry >audit-stress-expiry.log 2>&1
python3 audit_events.py stress-expiry >events-stress-expiry.log 2>&1
python3 audit_search.py smoke smoke-b8 >audit-smoke-negative.log 2>&1
python3 analyze.py >analysis.log
python3 diagnose_tail.py >tail-diagnosis.log
python3 diagnose_admission.py >admission-diagnosis.log
python3 make_report.py
python3 collect_provenance.py
touch POSTCHECKED
