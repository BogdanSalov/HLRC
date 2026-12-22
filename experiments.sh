#!/bin/sh
# Matched training runs. Use a new directory to avoid replacing existing weights.
set -eu
out=${1:-experiments}
epochs=${2:-5}
mkdir "$out"
run() {
    name=$1
    shift
    ./hlrc train --weights "$out/$name.bin" --epochs "$epochs" --gen-len 0 --diagnostics "$@" > "$out/$name.log"
    printf '%s ' "$name"
    grep '^epoch=' "$out/$name.log" | tail -1
}
run baseline
run no_anchors --anchors 0
run no_levels --levels 0
for beta in 0.10 0.25 0.50 0.75; do
    run "beta_$beta" --beta "$beta"
done
run dim128 --dim 128
run classic --norm-bound classic
run sgd --optimizer sgd --lr 0.05
run longer_solver --max-iters 16 --tol 0.0001
run learned --learn-decay
run no_fast --fast-channels 0
run no_aging --anchor-tau 0
run no_context --context-gain 0
