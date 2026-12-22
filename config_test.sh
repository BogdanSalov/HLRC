#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'ROMEO: What light through yonder window breaks?' > "$tmp/input.txt"
cat > "$tmp/run.cfg" <<'END'
[common]
corpus = input.txt
weights = weights.bin
gen_len = 0
[train]
dim = 64
seq_len = 256
batch_size = 4
epochs = 1
lr = 0.05
anchors = 8
levels = 4
threads = 8
[resume]
epochs = 2
[generate]
[info]
[compare]
epochs = 1
dim = 4
serial = true
END
./hlrc train --config "$tmp/run.cfg" >/dev/null
./hlrc --corpus "$tmp/input.txt" --weights "$tmp/reference.bin" --dim 64 --seq-len 256 --batch-size 4 --epochs 1 --lr 0.05 --anchors 8 --levels 4 --threads 8 --gen-len 0 >/dev/null
cmp "$tmp/weights.bin" "$tmp/reference.bin"
./hlrc generate --config "$tmp/run.cfg" --prompt "A = B #1" | grep -Fx 'A = B #1'
cmp "$tmp/weights.bin" "$tmp/reference.bin"
./hlrc resume --config "$tmp/run.cfg" >/dev/null
./hlrc info --config "$tmp/run.cfg" | grep 'batch_size=4 lr=0.05 trained_epochs=3'
./hlrc compare --config "$tmp/run.cfg" | grep 'transformer params='
printf '[train]\ncorpus=input.txt\nweights=x.bin\nseq_len=9\nseq-len=7\n' > "$tmp/bad.cfg"
if ./hlrc train --config "$tmp/bad.cfg" 2>/dev/null; then exit 1; fi

# Overlapping training blocks. A stride of a whole block changes nothing.
stride() { ./hlrc train --config "$tmp/run.cfg" --seq-len 8 --weights "$tmp/$1" --stride "$2" >/dev/null; }
stride off.bin 0
stride whole.bin 8
stride half.bin 4
cmp "$tmp/off.bin" "$tmp/whole.bin"
if cmp -s "$tmp/off.bin" "$tmp/half.bin"; then exit 1; fi
if stride bad.bin -1 2>/dev/null; then exit 1; fi

# Exercise the single configuration from a separate working directory.
cp config.cfg "$tmp/"
exe="$PWD/hlrc"
(
    cd "$tmp"
    "$exe" train --epochs 1 --gen-len 0 >/dev/null
    cmp weights.bin weights_best.bin
    cp weights.bin after_train.bin
    "$exe" info | grep 'trained_epochs=1'
    "$exe" generate --prompt 'JULIET:' --gen-len 0 | grep -Fx 'JULIET:'
    cmp weights.bin after_train.bin
    "$exe" resume --epochs 1 --gen-len 0 >/dev/null
    "$exe" info | grep 'trained_epochs=2'
    "$exe" compare --epochs 1 --dim 4 | grep 'transformer params='
)
printf '[common]\nweights=weights.bin\n[training]\ndim=1\n[generate]\nprompt="HELLO"\ngen_len=0\n' > "$tmp/other.cfg"
./hlrc generate --config "$tmp/other.cfg" | grep -Fx HELLO
printf 'dim=64\n' >> "$tmp/other.cfg"
if ./hlrc generate --config "$tmp/other.cfg" 2>/dev/null; then exit 1; fi
if ./hlrc train --config "$tmp/other.cfg" 2>/dev/null; then exit 1; fi

# The held-out suffix must never contribute to an update.
printf 'abcdefghijklmnop' > "$tmp/prefix"
printf 'QRST' > "$tmp/valid"
cat "$tmp/prefix" "$tmp/valid" > "$tmp/whole"
printf '[common]\ncorpus=whole\nweights=split.bin\nvalidation_split=0.2\n[train]\ndim=5\nseq_len=3\nepochs=2\ngen_len=0\n' > "$tmp/val.cfg"
./hlrc train --config "$tmp/val.cfg" > "$tmp/metrics"
test "$(grep -c '^epoch=.* loss=.* val_loss=[0-9]' "$tmp/metrics")" -eq 2
./hlrc train --config "$tmp/val.cfg" --corpus "$tmp/prefix" --validation-file "$tmp/valid" --weights "$tmp/explicit.bin" > "$tmp/metrics2"
grep '^epoch=' "$tmp/metrics" > "$tmp/rows"
grep '^epoch=' "$tmp/metrics2" | cmp - "$tmp/rows"
cmp "$tmp/split.bin" "$tmp/explicit.bin"
./hlrc train --config "$tmp/val.cfg" --corpus "$tmp/prefix" --validation-split 0 --weights "$tmp/off.bin" >/dev/null
tail -c +253 "$tmp/split.bin" > "$tmp/payload"
tail -c +253 "$tmp/off.bin" | cmp - "$tmp/payload"
printf '[resume]\nepochs=1\nvalidation_file=valid\ncorpus=prefix\n' >> "$tmp/val.cfg"
./hlrc resume --config "$tmp/val.cfg" | grep '^epoch=1 loss=.* val_loss='
if ./hlrc train --config "$tmp/val.cfg" --validation-file "$tmp/whole" 2>/dev/null; then exit 1; fi
