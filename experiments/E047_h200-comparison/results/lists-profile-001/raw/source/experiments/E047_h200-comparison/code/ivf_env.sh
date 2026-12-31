# The native strict256 library is linked against the 26.08 cuVS and RMM ABI.
source experiments/E047_h200-comparison/code/env.sh
export LD_LIBRARY_PATH="$PWD/build/laion-ivf/tools/compat:$(find "$PWD/build/strongdram/rapids" -type d \( -name lib -o -name lib64 -o -name '*.libs' \) | paste -sd:):$LD_LIBRARY_PATH"
