#!/bin/bash
set -e
cd /home/kec23008/hbf-gemm-layout-2026-11-20
for family in h8 g8 t4prefetch; do
 variants=6
 if [ "$family" = t4prefetch ]; then variants=2; fi
 for mode in memcheck racecheck; do
  CUDA_VISIBLE_DEVICES=1 TEST_LIB="lib$family.so" NUM_VARIANTS="$variants" TEST_OUT="sanitizer_${family}_${mode}.json" /usr/local/cuda/bin/compute-sanitizer --tool "$mode" --error-exitcode 1 /home/kec23008/miniconda3/envs/gpu-anns/bin/python test_kernels.py > "sanitizer_${family}_${mode}.log" 2>&1
 done
done
