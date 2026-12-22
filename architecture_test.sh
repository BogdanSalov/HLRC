#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
head -c 1100 LICENSE >"$tmp/input.txt"
sed 's/^phase_memory = false/phase_memory = true/;s/^solver = fixed/solver = hybrid/' config.cfg >"$tmp/config.cfg"
set -- --config "$tmp/config.cfg"
train() {
    ./hlrc train --config "$tmp/config.cfg" --dim 12 --seq-len 23 --gen-len 0 --threads 1 \
      --prediction-error-memory --transition-memory --anchor-utility --second-order \
      --dynamic-multigrid --hypothesis-memory --learn-decay --diagnostics "$@"
}
train --epochs 2 >"$tmp/train"
grep -q 'error_rms=.*interaction_rms=.*transition_hit_pct=.*protected_keys=.*segments=.*hypothesis_entropy=' "$tmp/train"
cp "$tmp/weights.bin" "$tmp/ref"
./hlrc info "$@" | grep -q 'version=9 .*architecture=phase-memory+.*adaptive+anderson'
train --epochs 1 >/dev/null
./hlrc resume "$@" --epochs 1 --gen-len 0 >/dev/null
cmp "$tmp/ref" "$tmp/weights.bin"
./hlrc quantize "$@" --weight-type int4 >/dev/null
./hlrc info --weights "$tmp/weights_int4.bin" | grep -q 'version=9 .*weight_type=int4 compact=1 .*architecture=phase-memory'
./hlrc generate "$@" --seed 7 --gen-len 128 >"$tmp/cached"
./hlrc generate "$@" --seed 7 --gen-len 128 --no-cache | cmp - "$tmp/cached"
./hlrc evaluate "$@" --solver fixed --phase-memory false >"$tmp/output"
grep -q '^active_architecture=prediction-error-memory.*hypothesis-memory$' "$tmp/output"
./hlrc experiment "$@" --dim 12 --threads 1 --suite all --seeds 3,4 --gen-len 8 >"$tmp/exp"
test "$(grep -c '^result ' "$tmp/exp")" -eq 16
grep -q 'summary variant=baseline mean_val=.* mean_delta=0 paired_sd=0' "$tmp/exp"
grep -q '^contribution=phase-memory val_loss_reduction=' "$tmp/exp"
grep -q 'peak_KiB=.*rss_pct=.*budget=' "$tmp/exp"
cmp "$tmp/ref" "$tmp/weights.bin"
if train --phase-channels 3 --epochs 1 >/dev/null 2>&1; then exit 1; fi
if train --solver bogus --epochs 1 >/dev/null 2>&1; then exit 1; fi
./hlrc evaluate "$@" --ablate >"$tmp/ablate"
test "$(grep -c '^ablation=' "$tmp/ablate")" -eq 19
grep -q '^ablation=no_phase-memory .*delta_val=' "$tmp/ablate"
cmp "$tmp/ref" "$tmp/weights.bin"
# Switches with their own tensors: stored in the checkpoint and fixed there.
./hlrc train "$@" --weights "$tmp/assoc.bin" --dim 12 --seq-len 23 --gen-len 0 --threads 1 \
    --associative-memory --associative-heads 3 --byte-shift --epochs 1 >/dev/null
./hlrc info --weights "$tmp/assoc.bin" | grep -q 'version=9 .*associative-memory+byte-shift .*associative_heads=3'
./hlrc generate "$@" --weights "$tmp/assoc.bin" --seed 5 --gen-len 64 >"$tmp/cached"
./hlrc generate "$@" --weights "$tmp/assoc.bin" --seed 5 --gen-len 64 --no-cache | cmp - "$tmp/cached"
if ./hlrc generate "$@" --weights "$tmp/assoc.bin" --byte-shift false >/dev/null 2>&1; then exit 1; fi
if ./hlrc generate "$@" --weights "$tmp/ref" --associative-memory >/dev/null 2>&1; then exit 1; fi
if ./hlrc train "$@" --associative-heads 5 --associative-memory --dim 12 --epochs 1 >/dev/null 2>&1; then exit 1; fi
./hlrc evaluate "$@" --weights "$tmp/assoc.bin" --ablate | grep -q '^ablation=no_associative-memory '
