# BodyWash

**BodyWash** is a matrix optimizer for conflicting gradient streams that operates in the eigenbasis of the symmetric Cross-Gram matrix. This repository provides both a standalone optimizer package (`bodywash`, with PyTorch and JAX/Optax backends) and a clean asynchronous reinforcement learning with verifiable rewards (Async RLVR) training codebase for `Qwen3-0.6B` and `Qwen3-30B-A3B`.

## Method Overview

Given two momentum matrices $M_1, M_2 \in \mathbb{R}^{m \times n}$ (transposed when $m < n$ so $m \ge n$), BodyWash separates cooperative and conflicting input feature directions via the symmetric Cross-Gram matrix $S = \tfrac{1}{2}(M_1^\top M_2 + M_2^\top M_1) = V \Lambda V^\top$. For each eigenmode $v_i$, the eigenvalue $\lambda_i = \langle M_1 v_i, M_2 v_i \rangle$ directly reveals whether the two streams agree ($\mathcal{V}_+$, $\lambda_i \ge 0$) or oppose ($\mathcal{V}_-$, $\lambda_i < 0$).

```python
def bodywash(M1, M2, kappa=0.5):
    # (a) Cross-Gram eigenbasis (V_+, V_-)
    S = 0.5 * (M1.T @ M2 + M2.T @ M1)
    lam, V = eigh(S)
    U1, U2 = M1 @ V, M2 @ V
    pos = lam >= 0

    # (b) Pre-polar filtering + Muon polar orthogonalization
    O = polar((U1 + U2 * pos) @ V.T)

    # (c) Post-polar damping on conflicting modes V_-
    c = clip(-cos_sim(U1, U2, dim=0), 0.0, 1.0)
    w = where(pos, 1.0, kappa * (1.0 - c))
    return ((O @ V) * w) @ V.T
```

For non-matrix parameters (1D norms, biases, embeddings, language-model heads, and Mixture-of-Experts routers), BodyWash applies the exact $n = 1$ specialization along the last dimension together with an uncancelled second-moment estimate $\nu_t = \beta_2 \nu_{t-1} + (1 - \beta_2)(g_1^2 + g_2^2)$ inside decoupled AdamW.

## Repository Layout

```text
bodywash/
├── bodywash/
│   ├── torch_optim.py   # Standard PyTorch Optimizer (BodyWash) + functional API
│   └── jax_optim.py     # Standard JAX/Optax GradientTransformation (bodywash) + functional API
├── rlvr/
│   ├── train_rl.py      # Async RLVR training loop with sign-bucketed dual-stream backward
│   ├── optimizers.py    # Sharded dense & 4D MoE RLVR optimizers (BodyWash + baselines)
│   ├── losses.py        # REINFORCE, IS corrections (TIS/MIS/PPO/DAPO), Score Centering
│   ├── rollout.py       # Prompt tokenization and verifiers rollout scoring
│   ├── runtime.py       # Windowed rollout prefetch pipeline and parallel math verification
│   ├── envs/            # Countdown and INTELLECT-Math environments
│   └── models/          # Qwen3 dense/MoE JAX model, FP8/NVFP4 quantization, KV sampling
├── configs/             # YAML presets for Qwen3-0.6B Countdown and Qwen3-30B-A3B Math
└── scripts/             # Launch scripts for BodyWash and core baselines
```

## Installation

Install the core package with whichever framework backend you need:

```bash
# Core package + PyTorch backend
pip install -e ".[torch]"

# Core package + JAX / Optax backend
pip install -e ".[jax]"

# Full Async RLVR stack (Linux + CUDA GPU; install CUDA-enabled JAX first)
pip install -U "jax[cuda12]"
pip install -e ".[rlvr]"
```

## Quick Start: Standalone Optimizer

### PyTorch (`torch.optim.Optimizer`)

`BodyWash` follows the standard PyTorch `Optimizer` interface and automatically routes 2D projection matrices to the spectral BodyWash branch while routing 1D norms, biases, embeddings, and heads to the AdamW branch.

```python
from bodywash import BodyWash

optimizer = BodyWash.from_named_parameters(
    model.named_parameters(),
    lr=3.5e-5,               # Matrix branch learning rate
    lr_1d=5.0e-6,            # 1D / embedding / head AdamW learning rate
    kappa=0.5,               # Default 0.5 (MMSE); set 1.0 for pure (1 - c_i) linear damping
    conflict_mode="keep_one",# "keep_one" | "keep_both" | "drop_both"
    beta=0.9,
    weight_decay=1e-4,
    solver="eigh",           # "eigh" (exact, default) | "qdwh" (fast Cholesky-Halley sign)
)

# Two-backward dual-stream step
optimizer.zero_grad()
loss_primary.backward()
optimizer.stash_primary_grads()  # saves G1 and clears .grad

loss_secondary.backward()
metrics = optimizer.step(return_metrics=True)  # uses stashed G1 and current .grad as G2
```

You can also pass gradient lists or mappings explicitly without stashing (`optimizer.step(grads_primary=g1, grads_secondary=g2)`), or call `optimizer.step()` with a single gradient stream to fall back cleanly to hybrid Muon + AdamW.

### JAX / Optax (`optax.GradientTransformation`)

The JAX backend exposes a standard Optax transformation that accepts a `(grads_primary, grads_secondary)` tuple (or a single gradient PyTree for standard Muon + AdamW fallback).

```python
import optax
from bodywash import bodywash

tx = bodywash(
    lr=3.5e-5,
    lr_1d=5.0e-6,
    kappa=0.5,               # Default 0.5; try 0.8, 1.0, 0.0, or "adaptive"
    conflict_mode="keep_one",
    beta=0.9,
    weight_decay=1e-4,
)

opt_state = tx.init(params)
updates, opt_state = tx.update((grads_primary, grads_secondary), opt_state, params)
params = optax.apply_updates(params, updates)
```

## Tunable Hyperparameters

All key algorithm knobs are exposed as optimizer arguments rather than fixed constants:

| Parameter | Default | Description and tuning guidance |
|---|---|---|
| `kappa` | `0.5` | Post-polar damping multiplier on conflicting modes $\mathcal{V}_-$: $w_i = \kappa (1 - c_i)$.<br>• **`0.5` (default)**: MMSE half-step damping $0.5(1 - c_i)$, best default for noisy dual streams such as asynchronous/quantized RLVR.<br>• **`1.0`**: Pure linear cosine attenuation $1 - c_i$ without the extra $0.5\times$ shrink. Retains larger steps on mildly conflicting modes, useful when the primary stream is clean supervised data or conflict is mild.<br>• **`0.8`** (any float in `[0, 1]`): Smooth interpolation between `0.5` and `1.0`.<br>• **`0.0`**: Hard projection onto $\mathcal{V}_+$ (zeros out all conflicting modes).<br>• **`"adaptive"`**: Matrix-level $R^2$ schedule $\kappa_{\mathrm{mat}} = \tfrac{1}{2}(1 + c_{\mathrm{mat}}^2) \in [0.5, 1.0]$. |
| `kappa_1d` | `None` | Optional override of `kappa` for the 1D / row-sparse AdamW branch (`None` inherits `kappa`). |
| `conflict_mode` | `"keep_one"` | Pre-polar rule on $\mathcal{V}_-$: `"keep_one"` ($M_1 + M_2 P_+$), `"drop_both"` ($(M_1 + M_2) P_+$), or `"keep_both"` ($M_1 + M_2$). |
| `post_polar_damping` | `True` | Toggles post-polar mode weighting on $\mathcal{V}_-$. |
| `beta` | `0.9` | Dual-stream EMA momentum for matrix parameters. |
| `betas_1d` | `(0.9, 0.999)` | AdamW momentum and uncancelled second-moment decay rates for 1D/row parameters. |
| `polar_steps` | `5` | Number of quintic Newton–Schulz iterations for the Muon polar factor. |
| `solver` *(PyTorch)* | `"eigh"` | `"eigh"` for exact per-mode eigendecomposition, or `"qdwh"` for fast IEEE-fp32 Cholesky–Halley matrix sign on large matrices. |

## Asynchronous RLVR Experiments

The `rlvr/` module reproduces asynchronous and quantized RLVR training with zero vocabulary logprobs required by BodyWash. Positive-advantage ($A > 0$) and negative-advantage ($A < 0$) completions are accumulated via pure-sign micro-batch bucketing (`opt.dual_sign_bucket_size`), keeping total backward compute at $\le 1.0\times$ relative to single-stream training.

### Qwen3-0.6B on Countdown (1 GPU)

```bash
# BodyWash (default kappa=0.5), BF16 stale=64
bash scripts/run_06b_countdown.sh bodywash bf16 64 0

# BodyWash with FP8 weights + FP8 KV cache, stale=256, custom kappa=1.0
bash scripts/run_06b_countdown.sh bodywash fp8 256 0 opt.kappa=1.0

# Core baselines (same stale/quantized sampler)
bash scripts/run_06b_countdown.sh sc_muon bf16 64 0     # Score Centering + Muon
bash scripts/run_06b_countdown.sh muon bf16 64 0        # Plain Muon (SC-free)
bash scripts/run_06b_countdown.sh sym_pcgrad bf16 64 0  # Dual-Stream Sym-PCGrad + Muon
bash scripts/run_06b_countdown.sh sc_sgd bf16 64 0      # Score Centering + SGD
```

### Qwen3-30B-A3B MoE on INTELLECT-Math (4 GPUs, TP4)

```bash
# BodyWash with W8A16 FP8 + FP8 KV cache, stale=64
bash scripts/run_30b_math.sh bodywash fp8 64 0

# BodyWash with NVFP4 + FP4 KV cache, stale=64
bash scripts/run_30b_math.sh bodywash nvfp4 64 0

# Core baselines
bash scripts/run_30b_math.sh sc_muon fp8 64 0
bash scripts/run_30b_math.sh sym_pcgrad nvfp4 64 0
```

You can also run the trainer directly with any YAML config and OmegaConf overrides:

```bash
python -m rlvr.train_rl --config configs/qwen3_06b_countdown_bf16.yaml \
    opt.optimizer=bodywash opt.kappa=0.5 sampler.staleness=256 run.seed=1
```

## License & Acknowledgments

Released under the MIT License (see [LICENSE](LICENSE)). The asynchronous RLVR harness under `rlvr/` builds on [score-centering](https://github.com/martin-marek/score-centering) (MIT License).
