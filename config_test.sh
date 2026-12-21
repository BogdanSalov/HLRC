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

# Exercise the single configuration from a separate working directory.
cp config.cfg "$tmp/"
exe="$PWD/hlrc"
(
    cd "$tmp"
    "$exe" train --epochs 1 --gen-len 0 >/dev/null
    cmp weights.bin reference.bin
    "$exe" info | grep 'trained_epochs=1'
    "$exe" generate --prompt 'JULIET:' --gen-len 0 | grep -Fx 'JULIET:'
    cmp weights.bin reference.bin
    "$exe" resume --epochs 1 --gen-len 0 >/dev/null
    "$exe" info | grep 'trained_epochs=2'
    "$exe" compare --epochs 1 --dim 4 | grep 'transformer params='
)
printf '[common]\nweights=weights.bin\n[training]\ndim=1\n[generate]\nprompt="HELLO"\ngen_len=0\n' > "$tmp/other.cfg"
./hlrc generate --config "$tmp/other.cfg" | grep -Fx HELLO
printf 'dim=64\n' >> "$tmp/other.cfg"
if ./hlrc generate --config "$tmp/other.cfg" 2>/dev/null; then exit 1; fi
if ./hlrc train --config "$tmp/other.cfg" 2>/dev/null; then exit 1; fi
