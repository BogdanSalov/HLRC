#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
head -c 810 LICENSE > "$tmp/data"
set -- --corpus "$tmp/data" --weights "$tmp/run.bin" --gen-len 0 --threads 1
./hlrc train "$@" --dim 9 --seq-len 17 --learn-decay --epochs 6 --early-stopping-patience 2 --lr 0 --ngrams --diagnostics > "$tmp/out"
test "$(grep -c '^ngram=' "$tmp/out")" -eq 4
grep -q '^epoch=3 .*L3_residual=.*anchor_replacements=.*loss_mod16=.*early_stop' "$tmp/out"
./hlrc info --weights "$tmp/run_best.bin" | grep -q 'version=6 .*learn_decay=1 .*trained_epochs=1 '
./hlrc info --weights "$tmp/run.bin" | grep -q 'trained_epochs=3 '
./hlrc train "$@" --dim 9 --seq-len 17 --learn-decay --epochs 2 >/dev/null
cp "$tmp/run.bin" "$tmp/ref"
./hlrc train "$@" --dim 9 --seq-len 17 --learn-decay --epochs 1 >/dev/null
./hlrc resume "$@" --epochs 1 >/dev/null
cmp "$tmp/run.bin" "$tmp/ref"
./hlrc generate --weights "$tmp/run.bin" --seed 123 >"$tmp/cached"
./hlrc generate --weights "$tmp/run.bin" --seed 123 --no-cache | cmp - "$tmp/cached"
if ./hlrc train "$@" --best-weights "$tmp/data" 2>/dev/null; then exit 1; fi
if ./hlrc train "$@" --clip-norm -1 2>/dev/null; then exit 1; fi
