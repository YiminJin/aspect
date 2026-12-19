#!/usr/bin/env bash
# Retain the unmodified native bytes (including long-double padding) and
# verify every archived file by re-reading the tar stream. Use one thread.
set -euo pipefail
name=$1
folder="$w/$name"
output="$x/native"
mkdir -p "$output"
test ! -e "$output/$name.tar.zst"
(
  cd "$folder"
  # The completed trajectories already contain the linked binary prefix.
  # For earlier segments keep the restore, controller and attempt records.
  if test "${2:-}" = segment; then
    find . -maxdepth 1 -type f ! -name 'step*.bin' ! -name 'high*.bin' ! -name 'rejected*.bin' -print0
    if test -n "${3:-}"; then
      find . -maxdepth 1 -type f -name 'step*.bin' -print0 | while IFS= read -r -d '' file; do
        number=${file:6:4}
        if ((10#$number>$3)); then printf '%s\0' "$file"; fi
      done
    fi
  else
    find . -maxdepth 1 -type f -print0
  fi | LC_ALL=C sort -z > "$output/$name.files"
  # Keep the final snapshot as well as the separately copied physical parents.
  if test -f restart/last_good_checkpoint.txt; then
    last=$(cat restart/last_good_checkpoint.txt)
    cpdir=restart/$(printf '%02d' "$last")
    if ! test -d "$cpdir"; then cpdir=restart/$last; fi
    find "$cpdir" -type f -print0 | LC_ALL=C sort -z >> "$output/$name.files"
    printf 'restart/last_good_checkpoint.txt\0' >> "$output/$name.files"
  fi
  xargs -0 sha256sum < "$output/$name.files" > "$output/$name.sha256"
  tar -cf - --null -T "$output/$name.files" | zstd -q -T1 -6 -o "$output/$name.tar.zst"
  zstd -qdc "$output/$name.tar.zst" | tar -df -
)
(cd "$output" && sha256sum "$name.tar.zst" "$name.sha256")
