# Linux full-library sanitizer replay of native top100 candidates

Current generated CHECK EventLab source was copied to cloudsys01 and independently compiled as a complete library, not merely an instrumented probe linked to a native library. Compiler/cache/build records retained. Flags: -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -g; both HBF_DEVICE_INDEX_ORACLE=1 and HBF_FCFS_SCAN_ORACLE=1. Probe additionally uses -ffp-contract=off. Runtime ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1.

Two actual saved native-FAISS candidate sets (128/512; two queries each) execute the full packed-v1 bounded-frame path. Both exit 0, no sanitizer diagnostics; stdout AND stderr exactly equal haven-faiss-top100-v1. Full lifecycle reference and independent integer scalar top100 ground truth pass. No new Faiss training, performance experiment, or hardware calibration. This is CPU Linux sanitizer evidence, not A6000 or HBM measurement.

The new stdlib replay checks source hashes, exact ground truth and native-candidate input identity before launching the runtime. Three negative evidence-input mutations fail before runtime with valid=false. CI now runs the replay against its own full-library sanitized build and retains artifacts. Probe/replay sources match the hashes in hashes.txt. Derived base.bin/queries.bin are omitted: reconstruct them from pinned haven-faiss-frames-v1 gzip files as the replay script does.

Reproduce: python3 tests/haven_faiss_top100_replay.py BUILD/haven_online_probe calibration/haven-faiss-frames-v1 calibration/haven-faiss-top100-v1 OUTPUT. Negative checks: python3 tests/haven_top100_replay_negative.py. All calibration/performance gates remain closed.
