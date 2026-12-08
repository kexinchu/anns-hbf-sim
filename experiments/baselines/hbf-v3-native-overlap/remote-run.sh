set -eu
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/home/kec23008/anns-gpu-strong-20261106/venv/bin/python -u prepare.py
