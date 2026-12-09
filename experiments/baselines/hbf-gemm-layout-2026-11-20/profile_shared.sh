#!/bin/bash
set -e
P=/home/kec23008/hbf-gemm-layout-2026-11-20
cd /home/kec23008/hbf-cutlass-2026-11-19
for spec in baseline:h8:-1 compact:h8:4 padded:g8:4 transpose:t4:1; do
 IFS=: read -r label family variant <<< "$spec"
 sudo -n env CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 FAMILY="$family" VARIANT="$variant" /usr/local/bin/ncu --target-processes all --kernel-name 'regex:mainloop|cutlass_grouped' --launch-skip 1 --launch-count 1 --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum --force-overwrite -o "$P/${label}_shared" /home/kec23008/miniconda3/envs/gpu-anns/bin/python "$P/profile.py" > "$P/${label}_shared.log" 2>&1
 /usr/local/bin/ncu --import "$P/${label}_shared.ncu-rep" --page raw --csv > "$P/${label}_shared_raw.csv"
done
