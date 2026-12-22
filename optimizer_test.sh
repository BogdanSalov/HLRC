#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
head -c 420 LICENSE >"$tmp/input"
for opt in sgd momentum rmsprop adam adamw; do
    set -- --corpus "$tmp/input" --dim 9 --seq-len 17 --batch-size 2 --serial --gen-len 0 --norm-bound gram --optimizer "$opt"
    ./hlrc train "$@" --weights "$tmp/full" --epochs 3 --diagnostics >"$tmp/output"
    grep -q 'grad_norm=.*L3_sat=' "$tmp/output"
    ./hlrc train "$@" --weights "$tmp/part" --epochs 1 >/dev/null
    ./hlrc resume --corpus "$tmp/input" --weights "$tmp/part" --epochs 2 --gen-len 0 >/dev/null
    cmp "$tmp/full" "$tmp/part"
    ./hlrc info --weights "$tmp/full" | grep -q "optimizer=$opt "
done
./hlrc evaluate --corpus "$tmp/input" --weights "$tmp/part" --ablate >"$tmp/score"
grep -q '^val_loss=' "$tmp/score"
test "$(grep -c '^ablation=' "$tmp/score")" -eq 10
./hlrc evaluate --validation-file "$tmp/input" --weights "$tmp/part" >/dev/null
for run in 1 2; do
    ./hlrc generate --weights "$tmp/part" --seed 22 --top-k 5 --top-p .9 --temperature .8 >"$tmp/gen$run"
done
cmp "$tmp/gen1" "$tmp/gen2"
cmp "$tmp/full" "$tmp/part"
if ./hlrc generate --weights "$tmp/part" --top-p 2 >/dev/null 2>&1; then exit 1; fi
./hlrc resume --corpus "$tmp/input" --weights "$tmp/part" --epochs 1 --optimizer momentum --warmup-steps 0 --gen-len 0 | grep -q ' lr=0.01'
