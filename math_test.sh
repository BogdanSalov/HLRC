#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
head -c 540 LICENSE > "$tmp/input.txt"
sed 's/^math = fp32$/math = bf16/' config.cfg > "$tmp/config.cfg"
set -- --config "$tmp/config.cfg" --dim 9 --seq-len 17 --epochs 1 --threads 1 --gen-len 0
./hlrc train "$@" >/dev/null
./hlrc info --weights "$tmp/weights.bin" | grep -q ' math=bf16 '
modes="log fp32 bf16"
if printf '' | "${CXX:-g++}" -dM -E -x c++ - | grep -q __FLT16_MANT_DIG__; then
    modes="$modes log16 fp16"
fi
for mode in $modes; do
    path="$tmp/$mode.bin"
    ./hlrc train "$@" --math "$mode" --weights "$path" >/dev/null
    ./hlrc info --weights "$path" | grep -q " math=$mode "
    cp "$path" "$tmp/saved"
    ./hlrc generate --weights "$path" --seed 39 --gen-len 80 > "$tmp/out"
    ./hlrc generate --weights "$path" --seed 39 --gen-len 80 --no-cache | cmp - "$tmp/out"
    ./hlrc evaluate --config "$tmp/config.cfg" --weights "$path" --math fp32 | grep -q '^val_loss='
    cmp "$path" "$tmp/saved"
    ./hlrc resume --config "$tmp/config.cfg" --weights "$path" --epochs 1 --gen-len 0 >/dev/null
    ./hlrc train "$@" --math "$mode" --weights "$tmp/full" --epochs 2 >/dev/null
    cmp "$path" "$tmp/full"
done
./hlrc resume --config "$tmp/config.cfg" --math fp32 --epochs 1 --gen-len 0 >/dev/null
./hlrc info --weights "$tmp/weights.bin" | grep -q ' math=fp32 '
./hlrc train "$@" --no-log --weights "$tmp/alias" >/dev/null
./hlrc train "$@" --math fp32 --weights "$tmp/new" >/dev/null
cmp "$tmp/new" "$tmp/alias"
if ./hlrc train "$@" --math bad 2>/dev/null; then exit 1; fi
if ./hlrc train "$@" --math log --no-log 2>/dev/null; then exit 1; fi
