#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 9 ]; then
  echo 'usage: run_case.sh starling|octopus split L maxW cache_nodes mem_L use_ratio threads output_prefix' >&2
  exit 2
fi
engine=$1
split=$2
search_l=$3
beam=$4
cache_nodes=$5
mem_l=$6
ratio=$7
threads=$8
output=$9
case "$engine" in starling|octopus) ;; *) exit 2 ;; esac
case "$split" in tune|test|profile) ;; *) exit 2 ;; esac
experiment_root=${BC_EXPERIMENT_ROOT:-/home/kec23008/bc-native-closedloop-20261123}
index_dir=${BC_PAGE_INDEX_DIR:-/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes}
export LD_LIBRARY_PATH="$experiment_root/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="$threads"
export BC_WARMUP_FILE="$experiment_root/data/cachetrain.fbin"
export BC_CACHE_TRAIN_FILE="$experiment_root/data/cachetrain.fbin"
export BC_STATS_PREFIX="$output"
exec "$experiment_root/pagesearch/bin/$engine-search" \
  --data_type float --dist_fn l2 \
  --index_path_prefix "$index_dir/sift1m" --disk_file_path "$index_dir/sift1m_disk.index" \
  --query_file "$experiment_root/data/$split.fbin" --gt_file "$experiment_root/data/$split.truth" \
  --result_path "$output" -K 10 -L "$search_l" -W "$beam" -T "$threads" \
  --num_nodes_to_cache "$cache_nodes" --mem_L "$mem_l" \
  --mem_index_path "$index_dir/sift1m_nav_index" --use_page_search 1 --use_ratio "$ratio"
