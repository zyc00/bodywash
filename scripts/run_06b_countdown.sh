#!/usr/bin/env bash
# Single-GPU Qwen3-0.6B Countdown Async RLVR launcher.
#
# Usage:
#   bash scripts/run_06b_countdown.sh [METHOD] [PRECISION] [STALENESS] [SEED] [EXTRA_OVERRIDES...]
#
# Examples:
#   bash scripts/run_06b_countdown.sh bodywash bf16 64 0
#   bash scripts/run_06b_countdown.sh bodywash fp8 256 0 opt.kappa=1.0
#   bash scripts/run_06b_countdown.sh sc_muon bf16 64 0
#   bash scripts/run_06b_countdown.sh sym_pcgrad fp8 64 0
#   bash scripts/run_06b_countdown.sh sc_sgd bf16 64 0
set -euo pipefail

METHOD="${1:-bodywash}"
PREC="${2:-bf16}"
STALE="${3:-64}"
SEED="${4:-0}"
shift $(( $# >= 4 ? 4 : $# )) || true

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$PREC" == "bf16" ]]; then
  CFG="configs/qwen3_06b_countdown_bf16.yaml"
  FAST_KV="0"
  PREFIX="96"
elif [[ "$PREC" == "fp8" ]]; then
  CFG="configs/qwen3_06b_countdown_fp8.yaml"
  FAST_KV="1"
  PREFIX="134"
else
  echo "Unsupported precision: $PREC (use bf16 or fp8)" >&2
  exit 1
fi

EXTRA=()
SC_PIPE="0"
WIN_DEF="16"
SLOTS_DEF="1024"
case "$METHOD" in
  bodywash)
    EXTRA+=(opt.optimizer=bodywash opt.lr=3.5e-5 opt.lr_adamw=5.0e-6 rl.sc=false sampler.vocab_logprobs=null)
    ;;
  muon)
    EXTRA+=(opt.optimizer=muon opt.lr=2.5e-5 opt.lr_adamw=5.0e-6 rl.sc=false sampler.vocab_logprobs=null)
    ;;
  sc_muon)
    WIN_DEF="0"
    EXTRA+=(opt.optimizer=muon opt.lr=2.5e-5 opt.lr_adamw=5.0e-6 rl.sc=true sampler.vocab_logprobs=128)
    ;;
  sym_pcgrad)
    EXTRA+=(opt.optimizer=sym_pcgrad opt.lr=1.25e-5 opt.lr_adamw=5.0e-6 rl.sc=false sampler.vocab_logprobs=null)
    ;;
  sc_sgd)
    WIN_DEF="0"
    EXTRA+=(opt.optimizer=sgd opt.lr=0.01 opt.lr_schedule=constant opt.lr_schedule_total_steps=0 rl.sc=true sampler.vocab_logprobs=128)
    ;;
  *)
    echo "Unsupported method: $METHOD (use bodywash, muon, sc_muon, sym_pcgrad, or sc_sgd)" >&2
    exit 1
    ;;
esac

RUN_NAME="qwen3-06b-${PREC}-s${STALE}-${METHOD}-seed${SEED}"
BW_FAST_KV="${BW_FAST_KV:-$FAST_KV}" \
BW_SC_PIPELINE="${BW_SC_PIPELINE:-$SC_PIPE}" \
BW_WINDOW="${BW_WINDOW:-$WIN_DEF}" \
BW_SLOTS="${BW_SLOTS:-$SLOTS_DEF}" \
BW_PREFIX="${BW_PREFIX:-$PREFIX}" \
  python -m rlvr.train_rl --config "$CFG" \
    sampler.staleness="$STALE" \
    run.seed="$SEED" \
    log.run_name="$RUN_NAME" \
    "${EXTRA[@]}" \
    "$@"
