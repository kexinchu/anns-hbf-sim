#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -f CHECKED
python3 analyze.py >analysis.log
python3 diagnose_queue.py >queue-diagnosis.log
python3 queue_example.py >queue-example.log
python3 make_report.py
python3 make_conclusions.py
python3 collect_provenance.py
python3 final_acceptance.py
