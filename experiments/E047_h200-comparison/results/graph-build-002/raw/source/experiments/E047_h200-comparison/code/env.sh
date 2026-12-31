source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export CUDA_PATH=/home/kexin/.cache/uv/archive-v0/tKAOHUScqvmXuErX/nvidia/cuda_runtime
export LD_LIBRARY_PATH="$CUDA_PATH/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/laion-ivf-rabitq:$PWD/experiments/laion-ivf-rabitq/scale256:$PWD/experiments/laion-ivf-rabitq/scale:$PYTHONPATH"
