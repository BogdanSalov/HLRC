#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r configs "$tmp/"
printf 'ROMEO: What light through yonder window breaks?' > "$tmp/input.txt"
./hlrc --config "$tmp/configs/train.ini" --epochs 1 --gen-len 0 >/dev/null
./hlrc --corpus "$tmp/input.txt" --weights "$tmp/reference.bin" --dim 64 --seq-len 256 --batch-size 4 --epochs 1 --lr 0.05 --anchors 8 --levels 4 --threads 8 --gen-len 0 >/dev/null
cmp "$tmp/weights.bin" "$tmp/reference.bin"
./hlrc --config "$tmp/configs/generate.ini" --prompt "A = B #1" --gen-len 0 | grep -Fx 'A = B #1'
cmp "$tmp/weights.bin" "$tmp/reference.bin"
./hlrc --config "$tmp/configs/resume.ini" --epochs 2 --gen-len 0 >/dev/null
./hlrc --config "$tmp/configs/info.ini" | grep 'batch_size=4 lr=0.05 trained_epochs=3'
printf 'mode=generate\nweights=weights.bin\ndim=64\n' > "$tmp/bad.ini"
if ./hlrc --config "$tmp/bad.ini" 2>/dev/null; then exit 1; fi
printf 'mode=train\ncorpus=input.txt\nweights=x.bin\nseq_len=9\nseq-len=7\n' > "$tmp/bad.ini"
if ./hlrc --config "$tmp/bad.ini" 2>/dev/null; then exit 1; fi
printf 'mode=compare\ncorpus=input.txt\nepochs=1\ndim=4\nserial=true\n' > "$tmp/check.ini"
./hlrc --config "$tmp/check.ini" | grep 'transformer params='
