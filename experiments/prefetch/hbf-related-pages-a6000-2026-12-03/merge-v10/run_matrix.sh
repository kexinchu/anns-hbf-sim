#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-merge-v10-20261204
test -f NATIVE_GATE_PASS
mkdir -p tuning-ledgers
for config in '2048 1024' '8192 1024' '16384 1024' '16384 4096'; do
  read -r frames batch <<< "$config"
  python3 guard.py ./cosim_hbxim 48 52 0 0 "$frames" "$batch" 1 20 16 "tune-$frames-$batch.jsonl" >"tune-$frames-$batch.log" 2>&1
  mv hbxim-ledger-q48-k0-r0.jsonl "tuning-ledgers/ledger-$frames-$batch.jsonl"
done
python3 select_window.py >window_selection.log 2>&1
read -r frames batch <selected_window.cfg
python3 guard.py ./cosim_hbxim 80 144 0 4 "$frames" "$batch" 1 20 16 primary.jsonl >primary.log 2>&1
touch PRIMARY_COMPLETE
for mode in matched-window no-overlap deferred-single; do
  mkdir -p "$mode"
  cd "$mode"
  for file in cosim_hbxim libbackend.so queries.f32 gt.u32 guard.py merge_policy.cfg; do ln -sf ../"$file" "$file"; done
  if [ "$mode" = no-overlap ]; then control_frames="$frames"; control_batch="$batch"; ov=0; else control_frames=2048; control_batch=1024; ov=1; fi
  for k in 0 4; do
    if [ "$mode" = deferred-single ]; then
      MERGE_IMPL=faiss python3 guard.py ./cosim_hbxim 112 120 "$k" "$k" "$control_frames" "$control_batch" "$ov" 20 16 "control$k.jsonl" >"control$k.log" 2>&1
    else
      python3 guard.py ./cosim_hbxim 112 120 "$k" "$k" "$control_frames" "$control_batch" "$ov" 20 16 "control$k.jsonl" >"control$k.log" 2>&1
    fi
  done
  cd ..
done
/home/kec23008/miniconda3/bin/python audit_navigation.py >navigation_audit.log 2>&1
touch MATRIX_COMPLETE
