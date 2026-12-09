set -eu
export CUDA_VISIBLE_DEVICES=1
for split in tune test; do
 for R in 16 32; do
  for Q in 4 16; do
   for repeat in 0 1 2; do
    ./overlap "$split" "$R" 128 "$Q" "$repeat" > "$split-$R-$Q-$repeat.csv"
   done
  done
 done
done
nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none -o trace ./overlap test 32 24 4 0 > trace.csv
nsys export -t sqlite -o trace.sqlite trace.nsys-rep
