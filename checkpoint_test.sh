#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
model=$tmp/model
printf 'ROMEO: What light through yonder window breaks?' > "$tmp/data"
./hlrc --corpus "$tmp/data" --dim 9 --seq-len 7 --anchors 2 --levels 3 --max-iters 5 \
    --static --serial --beta .75 --single-scale --lr .02 --batch-size 3 --epochs 1 \
    --weights "$model" --gen-len 0 >/dev/null
./hlrc --info --weights "$model" | grep 'version=3 model=hlrc dim=9 seq_len=7.*batch_size=3 lr=0.02 trained_epochs=1'
cp "$model" "$tmp/original"
./hlrc --load-weights --weights "$model" --prompt ROMEO > "$tmp/result"
cmp "$model" "$tmp/original"
# Same payload under the historical text header.
printf 'HLRC2 hlrc 9 7 2 3 2 5 9.99999975e-05 0.75 01101\n' > "$tmp/old"
tail -c +97 "$model" >> "$tmp/old"
./hlrc --load-weights --weights "$tmp/old" --prompt ROMEO > "$tmp/result2"
tail -n +2 "$tmp/result" > "$tmp/body"
tail -n +2 "$tmp/result2" | cmp - "$tmp/body"
reject() {
    if ./hlrc --load-weights --weights "$@" --gen-len 0 >/dev/null 2>&1; then
        echo "unexpectedly accepted $*" >&2
        exit 1
    fi
}
reject "$model" --dim 10
reject "$model" --anchors 4
head -c 100 "$model" > "$tmp/bad"
reject "$tmp/bad"
printf 'HLRCBIN9' > "$tmp/bad"
reject "$tmp/bad"
./hlrc --load-weights --weights "$model" --corpus "$tmp/data" --epochs 2 --lr .01 --gen-len 0 >/dev/null
./hlrc --info --weights "$model" | grep 'batch_size=3 lr=0.01 trained_epochs=3'
for kind in rnn gru transformer; do
    ./hlrc --model "$kind" --dim 4 --corpus "$tmp/data" --epochs 1 --weights "$model" --gen-len 0 >/dev/null
    ./hlrc --load-weights --weights "$model" --gen-len 0 | grep "model=$kind "
done
