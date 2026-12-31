export LD_LIBRARY_PATH="$PWD/build/laion-ivf/tools/compat:$(find /home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia -mindepth 2 -maxdepth 2 -name lib -type d | paste -sd:)"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
export PATH="/home/kexin/GPU-CPU-ANNS/.venv/bin:$PATH"
export PYTHONPATH="$PWD/experiments/laion-ivf-rabitq"
