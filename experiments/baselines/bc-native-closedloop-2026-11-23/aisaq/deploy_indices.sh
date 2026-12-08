#!/usr/bin/env bash
# Run under the common measurement.lock; archive arrives on stdin.
set -euo pipefail
project=/home/kec23008/bc-native-closedloop-20261123
target=/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/aisaq
incoming="$target/.incoming-compact-auto-v1"
test ! -e "$target/compact"
test ! -e "$target/auto"
test ! -e "$incoming"
mkdir -p "$incoming"
tar -xf - -C "$incoming" --strip-components=1 indexes/compact indexes/auto
cd "$incoming"
awk '$2 ~ /^indexes\/(compact|auto)\// {sub(/^indexes\//,"",$2);print $1 "  " $2}' "$project/aisaq/deploy-inputs.sha256" | sha256sum -c -
mv compact "$target/compact"
mv auto "$target/auto"
cd "$target"
rmdir "$incoming"
printf '%s\n' 'AiSAQ compact and auto indices deployed and hash verified'
