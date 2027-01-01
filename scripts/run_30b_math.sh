#!/usr/bin/env bash
# 4-GPU Qwen3-30B-A3B MoE INTELLECT-Math Async RLVR launcher.
#
# Usage:
#   bash scripts/run_30b_math.sh [METHOD] [PRECISION] [STALENESS] [SEED] [EXTRA_OVERRIDES...]
#
# Examples:
#   bash scripts/run_30b_math.sh bodywash fp8 64 0
#   bash scripts/run_30b_math.sh bodywash nvfp4 64 0 opt.kappa=0.8
#   bash scripts/run_30b_math.sh sc_muon fp8 64 0
#   bash scripts/run_30b_math.sh sym_pcgrad nvfp4 64 0
set -euo pipefail

METHOD="${1:-bodywash}"
PREC="${2:-fp8}"
STALE="${3:-64}"
SEED="${4:-0}"
shift $(( $# >= 4 ? 4 : $# )) || true

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$PREC" == "fp8" ]]; then
  CFG="configs/qwen3_30b_math_fp8.yaml"
elif [[ "$PREC" == "nvfp4" ]]; then
  CFG="configs/qwen3_30b_math_nvfp4.yaml"
else
  echo "Unsupported precision: $PREC (use fp8 or nvfp4)" >&2
  exit 1
fi

EXTRA=()
SC_PIPE="0"
SC_WIN="0"
WIN_DEF="26"
SLOTS_DEF="768"
case "$METHOD" in
  bodywash)
    EXTRA+=(opt.optimizer=bodywash opt.lr=7.0e-5 opt.lr_adamw=1.0e-5 rl.sc=false sampler.vocab_logprobs=null)
    ;;
  muon)
    EXTRA+=(opt.optimizer=muon opt.lr=5.0e-5 opt.lr_adamw=1.0e-5 rl.sc=false sampler.vocab_logprobs=null)
    ;;
  sc_muon)
    SC_PIPE="1"
    SC_WIN="1"
    WIN_DEF="16"
    SLOTS_DEF="512"
    EXTRA+=(opt.optimizer=muon opt.lr=5.0e-5 opt.lr_adamw=1.0e-5 rl.sc=true sampler.vocab_logprobs=128)
    ;;
  sym_pcgrad)
    EXTRA+=(opt.optimizer=sym_pcgrad opt.lr=2.5e-5 opt.lr_adamw=1.0e-5 rl.sc=false sampler.vocab_logprobs=null)
    ;;
  sc_sgd)
    SC_PIPE="1"
    SC_WIN="1"
    WIN_DEF="16"
    SLOTS_DEF="512"
    EXTRA+=(opt.optimizer=sgd opt.lr=0.01 opt.lr_schedule=constant opt.lr_schedule_total_steps=0 rl.sc=true sampler.vocab_logprobs=128)
    ;;
  *)
    echo "Unsupported method: $METHOD (use bodywash, muon, sc_muon, sym_pcgrad, or sc_sgd)" >&2
    exit 1
    ;;
esac

RUN_NAME="qwen3-30b-${PREC}-s${STALE}-${METHOD}-seed${SEED}"
BW_VERIFY_WORKERS="${BW_VERIFY_WORKERS:-12}" \
BW_FAST_KV="${BW_FAST_KV:-1}" \
BW_FAST_EVAL="${BW_FAST_EVAL:-1}" \
BW_EVAL_SLOTS="${BW_EVAL_SLOTS:-512}" \
BW_SC_PIPELINE="${BW_SC_PIPELINE:-$SC_PIPE}" \
BW_SC_WINDOW="${BW_SC_WINDOW:-$SC_WIN}" \
BW_WINDOW="${BW_WINDOW:-$WIN_DEF}" \
BW_SLOTS="${BW_SLOTS:-$SLOTS_DEF}" \
BW_PREFIX="${BW_PREFIX:-128}" \
  python -m rlvr.train_rl --config "$CFG" \
    sampler.staleness="$STALE" \
    run.seed="$SEED" \
    log.run_name="$RUN_NAME" \
    "${EXTRA[@]}" \
    "$@"
