#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
head -c 720 LICENSE >"$tmp/input.txt"
cp config.cfg "$tmp/"
set -- --config "$tmp/config.cfg"
./hlrc train "$@" --dim 9 --learn-decay --epochs 1 --seq-len 19 --threads 1 --gen-len 0 >/dev/null
cp "$tmp/weights.bin" "$tmp/ref"
last=$(wc -c <"$tmp/ref")
for type in fp32 int16 int8 int6 int4 int3 int2; do
    file="$tmp/weights_$type.bin"
    ./hlrc quantize "$@" --weight-type "$type" >/dev/null
    size=$(wc -c <"$file")
    test "$size" -lt "$last"
    last=$size
    ./hlrc info --weights "$file" | grep -q "version=8 .*weight_type=$type compact=1"
    ./hlrc generate "$@" --weights "$file" --seed 73 --gen-len 100 | tail -c 101 >"$tmp/text"
    ./hlrc generate "$@" --weight-type "$type" --seed 73 --gen-len 100 | tail -c 101 | cmp - "$tmp/text"
    ./hlrc evaluate "$@" --weights "$file" | grep '^val_loss=' >"$tmp/score"
    ./hlrc evaluate "$@" --weight-type "$type" | grep '^val_loss=' | cmp - "$tmp/score"
done
if ./hlrc quantize "$@" --output "$tmp/weights.bin" 2>/dev/null; then exit 1; fi
if ./hlrc quantize "$@" --weight-type int1 2>/dev/null; then exit 1; fi
cmp "$tmp/ref" "$tmp/weights.bin"
./hlrc resume "$@" --weights "$tmp/weights_int4.bin" --epochs 1 --gen-len 0 >/dev/null
./hlrc info --weights "$tmp/weights_int4.bin" | grep -q 'weight_type=int4 compact=0 .*trained_epochs=2'
./hlrc train "$@" --dim 9 --learn-decay --weight-type int4 --math bf16 --epochs 1 --threads 1 --gen-len 0 >"$tmp/log"
loss=$(sed -n 's/^epoch=.* val_loss=\([^ ]*\).*/\1/p' "$tmp/log")
test -n "$loss"
./hlrc evaluate "$@" | grep -Fq "val_loss=$loss "
head -c 260 "$tmp/weights.bin" >"$tmp/bad"
if ./hlrc info --weights "$tmp/bad" >/dev/null 2>&1; then exit 1; fi
