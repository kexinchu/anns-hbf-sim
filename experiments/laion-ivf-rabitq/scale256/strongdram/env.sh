# Source from the repository root after installing version-pinned wheels in build/strongdram.
ANN_SHARED="$PWD/build/laion-ivf/tools/cagra-26.06"
ANN_RECOVERED="$PWD/build/strongdram"
ANN_CUDA_ROOT="/home/kexin/DAC-2027-archive-20261211/.venv-cua/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CUDA_PATH="$ANN_CUDA_ROOT"
export LD_LIBRARY_PATH="$PWD/build/laion-ivf/tools/compat:$(find "$ANN_RECOVERED/rapids" -type d \( -name lib -o -name lib64 -o -name '*.libs' \) | paste -sd:):$(find "$ANN_SHARED" -type d \( -name lib -o -name lib64 -o -name '*.libs' \) | paste -sd:):$ANN_CUDA_ROOT/lib"
export PYTHONPATH="$ANN_RECOVERED/python:$PWD/experiments/laion-ivf-rabitq/scale256:$PWD/experiments/laion-ivf-rabitq/scale:$PWD/experiments/laion-ivf-rabitq"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
