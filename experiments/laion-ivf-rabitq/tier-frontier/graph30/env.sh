source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
shared="$PWD/build/laion-ivf/tools/cagra-26.06"
export PYTHONPATH="$PWD/build/strongdram/python:$shared"
export LD_LIBRARY_PATH="$PWD/build/laion-ivf/tools/compat:$(find "$shared" -type d \( -name lib -o -name lib64 -o -name '*.libs' \) | paste -sd:):$CUDA_PATH/lib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
