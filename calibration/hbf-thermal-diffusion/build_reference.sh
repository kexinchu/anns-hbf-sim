#!/usr/bin/env bash
# Build the unmodified EPFL emulator and its pinned SuperLU dependency locally.
set -euo pipefail
out=$(realpath -m "${1:-build/hbf-ftl-audit/thermal-diffusion}")
revision=e215fdbf57502740eef77f6393a0ec22b20ab4cb
src="$out/3d-ice-3.1"
mkdir -p "$out"
if [[ ! -d "$src/.git" ]]; then
    git clone --depth 1 --branch 3.1 https://github.com/esl-epfl/3d-ice.git "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
git -C "$src" diff --quiet HEAD
archive="$out/superlu-4_3.tar.gz"
if [[ ! -f "$archive" ]]; then
    curl --fail --location https://portal.nersc.gov/project/sparse/superlu/superlu_4.3.tar.gz -o "$archive"
fi
echo "169920322eb9b9c6a334674231479d04df72440257c17870aaa0139d74416781  $archive" | sha256sum -c -
if [[ ! -d "$src/SuperLU_4.3" ]]; then
    tar xzf "$archive" -C "$src"
fi
sed "s@^SuperLUroot.*@SuperLUroot = $src/SuperLU_4.3@" \
    "$src/SuperLU_4.3/MAKE_INC/make.linux" > "$src/SuperLU_4.3/make.inc"
make -C "$src/SuperLU_4.3/SRC" -j4 double
make -C "$src" -j4 lib
make -C "$src/bin" 3D-ICE-Emulator "SLU_LIBS=-L$src/SuperLU_4.3/lib -lsuperlu_4.3 -l:libblas.so.3"
