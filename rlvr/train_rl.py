"""Asynchronous RLVR training with BodyWash and core baselines.

Supports deliberate train/inference mismatch (stale, noisy, or quantized
sampler weights and KV cache) across dense (Qwen3-0.6B Countdown) and MoE
(Qwen3-30B-A3B INTELLECT-Math) models.

Optimizers:
  - ``bodywash``   : Dual-stream BodyWash (Cross-Gram spectral filter + Muon polar
                     + post-polar damping ``w = kappa * (1 - c_i)`` on ``V_-``;
                     default ``opt.kappa=0.5``).
  - ``muon``       : Single-stream hybrid Muon + AdamW (also used for SC + Muon).
  - ``sym_pcgrad`` : Dual-stream symmetric per-matrix PCGrad + Muon/AdamW.
  - ``pcgrad``     : Dual-stream asymmetric per-matrix PCGrad + Muon/AdamW.
  - ``adamw``      : Standard Optax AdamW.
  - ``sgd``        : Standard Optax SGD (also used for SC + SGD).
"""

from __future__ import annotations

import os
import re
import time
from functools import partial

os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.85")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P, reshard
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from rlvr import losses, models, optimizers, rollout, utils
from rlvr.models import quant, sampling


DEFAULT_CFG = """
model:
  source: Qwen/Qwen3-0.6B
  weights_dir: ~/.cache/bodywash/weights
dtypes:
  sampler: bfloat16  # bfloat16 | float8_e4m3fn | w8a16_fp8_linear | nvfp4_linear | int8
sampler:
  shard:
    tp: null  # sampler tensor parallelism (null: all devices)
  staleness: 64  # extra rollouts per sampler weight refresh
  weight_noise_scale: 0.0  # optional fixed relative Gaussian weight perturbation
  kv_quant_bits: 0  # 0 (off) | fp8 | fp4 | 2..16 (intN)
  vocab_logprobs: null  # null (SC-free) | k (top-k for SC) | full (exact SC)
rl:
  num_prompts: 64
  group_size: 8
  seq_len: 512
  reward_mode: group_centered  # group_centered | plus_minus | plus_zero | zero_minus
  sc: false  # Score Centering baseline (requires sampler.vocab_logprobs != null)
  length_weight_power: 0  # -1 equal rollouts | 0 equal tokens | 1 extra length
  inner_epochs: 1
  is:
    level: token  # null (off) | token | seq_mean | seq_sum
    stat: ratio   # ratio | tv
    low: 0.0
    high: 2.0     # TIS2 default; use .inf for unclipped
    outside: clamp  # clamp | drop
    sign: both      # both | neg | pos | ppo
env:
  id: countdown  # countdown | intellect-math
  args: null
  prompt_format: chat  # chat (instruct/post-trained) | text (base models)
opt:
  optimizer: bodywash  # bodywash | muon | sym_pcgrad | pcgrad | adamw | sgd
  lr: 3.5e-5
  lr_adamw: 5.0e-6
  beta_muon: 0.9
  adam_b1: 0.9
  adam_b2: 0.999
  weight_decay: 1.0e-4
  polar_steps: 5
  # BodyWash tunable hyperparameters (not locked!)
  kappa: 0.5               # default 0.5 (MMSE); try 0.8, 1.0 (linear 1 - c_i), 0.0, or "adaptive"
  kappa_1d: null           # null -> inherits opt.kappa; or override 1D/row branch damping
  conflict_mode: keep_one  # keep_one | keep_both | drop_both
  post_polar_damping: true
  dual_momentum_bf16: false  # set true on 30B MoE to save HBM
  dual_sign_bucket_size: 64  # pure-sign micro-batch size (0 -> 2x full-batch fallback)
  dual_sign_bucket_small: 0  # optional second-tier tail bucket (e.g. 32/8 on 30B)
  lr_schedule: cosine  # constant | cosine
  lr_min_ratio: 0.5
  lr_schedule_total_steps: 0  # 0 -> stop.steps
  lr_warmup_steps: 0
stop:
  steps: 1200
  collapse: 0.0  # stop after 10 steps below fraction of peak reward (0 disables)
eval:
  num_prompts: 128
  every_steps: 20
log:
  project: bodywash-rlvr
  wandb_mode: disabled  # disabled | online | offline
  dir: ./outputs
  run_name: null
  save_model: false
  save_steps: ""
run:
  seed: 0
  start_step: 0
"""

SUPPORTED_OPTIMIZERS = ("bodywash", "muon", "sym_pcgrad", "pcgrad", "adamw", "sgd")
DUAL_STREAM_OPTIMIZERS = ("bodywash", "sym_pcgrad", "pcgrad")


def fixed_weight_delta(weights, key, scale: float):
    """Relative Gaussian weight perturbation, drawn once per run."""
    leaves, structure = jax.tree.flatten(weights)
    keys = jax.random.split(key, len(leaves))
    deltas = [
        scale * jax.random.normal(k, w.shape, w.dtype, out_sharding=w.sharding) * w
        for k, w in zip(keys, leaves)
    ]
    return jax.tree.unflatten(structure, deltas)


def parse_kappa(val):
    """Parse ``opt.kappa`` from YAML/CLI (float in [0, 1] or ``"adaptive"``)."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip().lower()
        if s == "adaptive":
            return "adaptive"
        val = float(s)
    f = float(val)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"opt.kappa must be in [0.0, 1.0] or 'adaptive', got {val!r}")
    return f


def validate_rl_config(cfg):
    """Validate configuration before loading model weights."""
    if cfg.rl.reward_mode not in losses.REWARD_MODES:
        raise ValueError(f"Unsupported rl.reward_mode: {cfg.rl.reward_mode!r}")
    if cfg.rl.length_weight_power not in (-1, 0, 1):
        raise ValueError("rl.length_weight_power must be -1, 0, or 1")
    if int(cfg.rl.inner_epochs) < 1:
        raise ValueError("rl.inner_epochs must be >= 1")
    if cfg.opt.optimizer not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unsupported opt.optimizer: {cfg.opt.optimizer!r}; expected one of {SUPPORTED_OPTIMIZERS}")
    parse_kappa(cfg.opt.kappa)
    if cfg.opt.kappa_1d is not None:
        parse_kappa(cfg.opt.kappa_1d)
    if cfg.opt.conflict_mode not in ("keep_one", "keep_both", "drop_both"):
        raise ValueError(f"Unsupported opt.conflict_mode: {cfg.opt.conflict_mode!r}")
    if cfg.rl.sc:
        vocab = cfg.sampler.vocab_logprobs
        if not (vocab == "full" or (isinstance(vocab, int) and vocab > 0)):
            raise ValueError("rl.sc=true requires sampler.vocab_logprobs='full' or a positive integer top-k")


def train(cfg):
    validate_rl_config(cfg)
    use_wandb = str(cfg.log.wandb_mode) != "disabled"
    if use_wandb and jax.process_index() == 0:
        import wandb

        wandb.init(
            project=cfg.log.project,
            mode=cfg.log.wandb_mode,
            name=cfg.log.run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    key = jax.random.key(cfg.run.seed)
    model = models.load(cfg.model.source, cfg.model.weights_dir)
    model.weights = jax.tree.map(lambda w: w.astype(jnp.float32), model.weights)
    trainer_mesh = jax.tree.leaves(model.weights)[0].sharding.mesh

    opt_name = str(cfg.opt.optimizer)
    is_dual_opt = opt_name in DUAL_STREAM_OPTIMIZERS
    kappa = parse_kappa(cfg.opt.kappa)
    kappa_1d = parse_kappa(cfg.opt.kappa_1d)
    total_sched_steps = int(cfg.opt.lr_schedule_total_steps) or int(cfg.stop.steps)

    if opt_name == "bodywash":
        optax_opt = None
        opt_state = optimizers.init_bodywash_state(
            model.weights, momentum_bf16=bool(cfg.opt.dual_momentum_bf16)
        )
    elif opt_name in ("pcgrad", "sym_pcgrad"):
        optax_opt = None
        opt_state = optimizers.init_pcgrad_state(
            model.weights, momentum_bf16=bool(cfg.opt.dual_momentum_bf16)
        )
    elif opt_name == "muon":
        optax_opt = None
        opt_state = optimizers.init_muon_state(model.weights)
    else:
        optax_opt = utils.make_optax_baseline(
            opt_name,
            lr=float(cfg.opt.lr),
            b2=float(cfg.opt.adam_b2),
            weight_decay=float(cfg.opt.weight_decay),
            schedule=str(cfg.opt.lr_schedule),
            total_steps=total_sched_steps,
            min_ratio=float(cfg.opt.lr_min_ratio),
            warmup_steps=int(cfg.opt.lr_warmup_steps),
        )
        opt_state = optax_opt.init(model.weights)

    run_dir = utils.start_run(cfg)
    is_cfg = {**cfg.rl["is"], "low": float(cfg.rl["is"].low), "high": float(cfg.rl["is"].high)}
    correction = None if is_cfg["level"] is None else losses.ISCorrection(**is_cfg).check()

    # Sampler mesh and precision (BF16 / FP8 / W8A16-FP8 / NVFP4 / INT8 + optional KV quant)
    sampler_tp = cfg.sampler.shard.tp or jax.device_count()
    sampler_mesh = jax.make_mesh(
        (jax.device_count() // sampler_tp, sampler_tp),
        ("data", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    sampler_dtype_name = str(cfg.dtypes.sampler)
    is_nvfp4 = sampler_dtype_name in ("nvfp4", "nvfp4_linear")
    is_w8a16 = sampler_dtype_name in ("w8a16_fp8", "w8a16_fp8_linear")
    quantize_embed = sampler_dtype_name not in ("nvfp4_linear", "w8a16_fp8_linear")
    sampler_dtype = "nvfp4" if is_nvfp4 else ("w8a16_fp8" if is_w8a16 else jnp.dtype(cfg.dtypes.sampler))
    quantized = is_nvfp4 or is_w8a16 or sampler_dtype.itemsize == 1
    float_dtype = jnp.bfloat16 if quantized else sampler_dtype

    copy_to_sampler = jax.jit(
        lambda weights: {k: w.astype(float_dtype) if w.ndim > 1 and "norm" not in k else w for k, w in weights.items()},
        out_shardings={k: NamedSharding(sampler_mesh, w.sharding.spec) for k, w in model.weights.items()},
    )
    noise = (
        copy_to_sampler(fixed_weight_delta(model.weights, jax.random.fold_in(key, 2), float(cfg.sampler.weight_noise_scale)))
        if float(cfg.sampler.weight_noise_scale) > 0.0
        else None
    )

    @partial(jax.jit, donate_argnums=() if quantized else (0,))
    def perturb_and_quantize(weights, noise_tree):
        if noise_tree is not None:
            weights = jax.tree.map(jnp.add, weights, noise_tree)
        return quant.quantize_tree(weights, sampler_dtype, quantize_embed=quantize_embed) if quantized else weights

    def sampler_snapshot(weights):
        weights = copy_to_sampler(jax.block_until_ready(weights))
        with jax.set_mesh(sampler_mesh):
            return perturb_and_quantize(weights, noise)

    sampler_forward = partial(model.forward, dtype=float_dtype, kv_quant_bits=cfg.sampler.kv_quant_bits)
    sampler_init_kv = partial(model.init_kv, dtype=float_dtype)
    eval_forward = partial(model.forward, dtype=jnp.bfloat16)

    env = rollout.load_env(cfg.env.id, **(OmegaConf.to_container(cfg.env.args) if cfg.env.args else {}))
    if int(os.getenv("BW_VERIFY_WORKERS", "1")) > 1 and cfg.env.id == "intellect-math":
        from rlvr.runtime import parallel_verify

        parallel_verify(env.rubric, int(os.environ["BW_VERIFY_WORKERS"]))

    dataset = env.get_dataset().shuffle(seed=cfg.run.seed)
    eval_rows = [dataset[i] for i in range(cfg.eval.num_prompts)]
    dataset = dataset.select(range(cfg.eval.num_prompts, len(dataset)))
    num_prompts, group_size, seq_len = cfg.rl.num_prompts, cfg.rl.group_size, cfg.rl.seq_len
    if cfg.eval.num_prompts % num_prompts != 0:
        raise ValueError("eval.num_prompts must be a multiple of rl.num_prompts")
    token_sharding = NamedSharding(trainer_mesh, P("data", None))
    head_sharding = NamedSharding(trainer_mesh, P("data", None, None))

    def sample(rows, weights, sample_key, forward, vocab_logprobs=None):
        rows_rep = [{**row, "example_id": i} for i, row in enumerate(rows) for _ in range(group_size)]
        tokens, prompt_lengths = rollout.prompt_buffer(rows_rep, model.tokenizer, seq_len, cfg.env.prompt_format)
        t0 = time.perf_counter()
        with jax.set_mesh(sampler_mesh):
            tokens, token_logprobs, vocab, head_logprobs, head_ids = sampling.generate(
                sample_key,
                model,
                weights,
                forward,
                sampler_init_kv,
                tokens,
                prompt_lengths,
                logprobs_dtype=jnp.float32 if vocab_logprobs == "full" else None,
                logprobs_topk=vocab_logprobs if isinstance(vocab_logprobs, int) else 0,
            )
            host_tokens = np.asarray(tokens)
        gen_s = time.perf_counter() - t0
        mask, lengths, texts = rollout.completions(host_tokens, prompt_lengths, model.tokenizer)
        batch = {
            "tokens": reshard(tokens, token_sharding),
            "mask": jax.device_put(mask, token_sharding),
            "sampling_token_logprobs": reshard(token_logprobs, token_sharding),
        }
        if head_ids is not None:
            batch |= {
                "center_ids": reshard(head_ids, head_sharding),
                "center_logprobs": reshard(head_logprobs, head_sharding),
            }
        truncated = (prompt_lengths + lengths >= seq_len) & (host_tokens[:, -1] != model.tokenizer.eos_token_id)
        stats = {"mean_completion_len": lengths.mean(), "frac_truncated": truncated.mean(), "gen_s": gen_s}
        t1 = time.perf_counter()
        scored = rollout.score(env.rubric, rows_rep, texts, group_size)
        stats["score_s"] = time.perf_counter() - t1
        return batch, vocab, scored, stats

    eval_key = jax.random.fold_in(key, 3)

    def evaluate() -> float:
        weights = copy_to_sampler(jax.block_until_ready(model.weights))
        if (
            os.getenv("BW_FAST_EVAL", "1") == "1"
            and sampler_mesh.shape["data"] == 1
            and len(eval_rows) >= num_prompts
            and len(eval_rows) % num_prompts == 0
        ):
            from rlvr.models.window import sample_window

            rows_rep = [
                {**row, "example_id": j}
                for s in range(0, len(eval_rows), num_prompts)
                for j, row in enumerate(eval_rows[s : s + num_prompts])
                for _ in range(group_size)
            ]
            tok_p, len_p = rollout.prompt_buffer(eval_rows, model.tokenizer, seq_len, cfg.env.prompt_format)
            tokens, prompt_lengths = np.repeat(tok_p, group_size, 0), np.repeat(len_p, group_size, 0)
            n_eval = len(rows_rep)
            eval_keys = [
                jax.device_put(jax.random.fold_in(eval_key, i), NamedSharding(sampler_mesh, P()))
                for i in range(0, len(eval_rows), num_prompts)
            ]
            slots = min(int(os.getenv("BW_EVAL_SLOTS", os.getenv("BW_SLOTS", "512"))), n_eval)
            slots = max(group_size, (slots // group_size) * group_size)
            prefix = min(int(os.getenv("BW_PREFIX", "128")), seq_len - 1)
            with jax.set_mesh(sampler_mesh):
                tok, _, _ = sample_window(
                    eval_keys,
                    model,
                    weights,
                    tokens,
                    prompt_lengths,
                    n_eval,
                    forward=eval_forward,
                    init_kv=sampler_init_kv,
                    slots=slots,
                    group=group_size,
                    prefix=prefix,
                )
                host_tokens = np.asarray(tok)
            _, _, texts = rollout.completions(host_tokens, prompt_lengths, model.tokenizer)
            b = num_prompts * group_size
            return float(
                np.mean(
                    [rollout.score(env.rubric, rows_rep[s : s + b], texts[s : s + b], group_size) for s in range(0, n_eval, b)]
                )
            )
        return float(
            np.mean(
                [
                    sample(eval_rows[i : i + num_prompts], weights, jax.random.fold_in(eval_key, i), eval_forward)[2]
                    for i in range(0, len(eval_rows), num_prompts)
                ]
            )
        )

    start_step = int(cfg.run.start_step)

    def _lr_mult(step_arr):
        return utils.lr_schedule_multiplier(
            step_arr + jnp.int32(start_step),
            schedule=str(cfg.opt.lr_schedule),
            total_steps=total_sched_steps,
            min_ratio=float(cfg.opt.lr_min_ratio),
            warmup_steps=int(cfg.opt.lr_warmup_steps),
        )

    @partial(jax.jit, donate_argnums=(0, 1))
    def optimize(weights, opt_state, batch):
        def objective_for_batch(w, b):
            hidden = model.forward(
                b["tokens"],
                w,
                dtype=jnp.bfloat16,
                logits=False,
                live=b["tokens"] != model.tokenizer.pad_token_id,
            )
            head_fn = lambda x: model.head(x, w, dtype=jnp.bfloat16)
            return losses.loss_fn_rl(
                hidden,
                head_fn,
                b,
                correction=correction,
                score_center=bool(cfg.rl.sc),
                length_weight_power=int(cfg.rl.length_weight_power),
            )

        if is_dual_opt:
            adv_full = batch["advantages"]
            bucket_sz = int(cfg.opt.dual_sign_bucket_size)
            bucket_sml = int(cfg.opt.dual_sign_bucket_small)

            if bucket_sz > 0 and int(cfg.rl.length_weight_power) == 0 and (not bool(cfg.rl.sc)):
                # Exact sign(A) pure-chunk gradient accumulation (<= 1.0x total backward cost)
                B_tot = int(adv_full.shape[0])
                if B_tot % bucket_sz != 0:
                    raise ValueError(f"Batch size B={B_tot} must be divisible by dual_sign_bucket_size={bucket_sz}")
                adv_rep = reshard(adv_full, P(None))
                mask_full = batch["mask"]
                mask_sh_full = jnp.roll(mask_full, -1, axis=1).at[:, -1].set(False)
                n_tok_full = jnp.maximum(mask_sh_full.sum().astype(jnp.float32), jnp.float32(1.0))

                pos_f = adv_rep > jnp.float32(0.0)
                neg_f = adv_rep < jnp.float32(0.0)
                n_pos = pos_f.sum().astype(jnp.int32)
                n_neg = neg_f.sum().astype(jnp.int32)

                pos_ord = jnp.argsort(jnp.where(pos_f, jnp.int32(0), jnp.int32(1)), stable=True)
                neg_ord = jnp.argsort(jnp.where(neg_f, jnp.int32(0), jnp.int32(1)), stable=True)
                batch_rep = {k: reshard(v, P(*([None] * v.ndim))) for k, v in batch.items()}
                bf16_exp = bool(cfg.opt.dual_momentum_bf16)
                z_grads = {
                    k_: jnp.zeros_like(
                        w_, dtype=(jnp.bfloat16 if (bf16_exp and optimizers.is_expert_key(k_, w_)) else jnp.float32)
                    )
                    for k_, w_ in weights.items()
                }

                def _chunk_loss_and_grad(w_, g_idx, s_val):
                    b_c = {}
                    for k_, v_ in batch_rep.items():
                        c_arr = v_[g_idx]
                        if k_ == "mask":
                            c_arr = c_arr & s_val[:, None]
                        elif k_ == "advantages":
                            c_arr = jnp.where(s_val, c_arr, jnp.float32(0.0))
                        elif k_ == "tokens":
                            c_arr = jnp.where(s_val[:, None], c_arr, jnp.int32(model.tokenizer.pad_token_id))
                        b_c[k_] = reshard(c_arr, P("data", *([None] * (c_arr.ndim - 1))))
                    m_sh_c = jnp.roll(b_c["mask"], -1, axis=1).at[:, -1].set(False)
                    n_tok_c = m_sh_c.sum().astype(jnp.float32)

                    def _obj_c(wf):
                        l_c, m_c = objective_for_batch(wf, b_c)
                        return l_c * (n_tok_c / n_tok_full), (m_c, n_tok_c)

                    (l_sc, (m_c, nt_c)), g_c = jax.value_and_grad(_obj_c, has_aux=True)(w_)
                    g_c = {k_: g_c[k_].astype(z_grads[k_].dtype) for k_ in z_grads}
                    return l_sc, g_c, m_c, nt_c

                def _scan_bucket(carry, xs):
                    gp_acc, gn_acc, l_acc, nt_acc, ent_acc, kl_acc, msk_acc, rho_acc, rho2_acc = carry
                    act, is_p, g_idx, s_val = xs

                    def _do(_):
                        l_c, g_c, m_c, nt_c = _chunk_loss_and_grad(weights, g_idx, s_val)
                        gp_n = jax.lax.cond(is_p, lambda _: jax.tree.map(jnp.add, gp_acc, g_c), lambda _: gp_acc, None)
                        gn_n = jax.lax.cond(is_p, lambda _: gn_acc, lambda _: jax.tree.map(jnp.add, gn_acc, g_c), None)
                        return (
                            gp_n,
                            gn_n,
                            l_acc + l_c,
                            nt_acc + nt_c,
                            ent_acc + m_c["pol_entropy"] * nt_c,
                            kl_acc + m_c["kl_samp_train"] * nt_c,
                            msk_acc + m_c["frac_masked"] * nt_c,
                            rho_acc + m_c["mean_rho"] * nt_c,
                            rho2_acc + m_c["mean_rho2"] * nt_c,
                        )

                    return jax.lax.cond(act, _do, lambda _: carry, None), None

                init_carry = (
                    z_grads,
                    z_grads,
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                )

                if bucket_sml > 0 and bucket_sml < bucket_sz:
                    if bucket_sz % bucket_sml != 0:
                        raise ValueError("dual_sign_bucket_size must be divisible by dual_sign_bucket_small")
                    n_pos_big = (n_pos + bucket_sml - 1) // bucket_sz
                    n_neg_big = (n_neg + bucket_sml - 1) // bucket_sz
                    pos_rem_start = n_pos_big * bucket_sz
                    neg_rem_start = n_neg_big * bucket_sz
                    rem_pos = jnp.maximum(n_pos - pos_rem_start, jnp.int32(0))
                    rem_neg = jnp.maximum(n_neg - neg_rem_start, jnp.int32(0))
                    n_pos_sml = (rem_pos + bucket_sml - 1) // bucket_sml
                    n_neg_sml = (rem_neg + bucket_sml - 1) // bucket_sml
                    n_pos_ch = n_pos_big + n_pos_sml
                    n_neg_ch = n_neg_big + n_neg_sml

                    K_big_max = B_tot // bucket_sz + 1
                    kb_grid = jnp.arange(K_big_max, dtype=jnp.int32)[:, None]
                    cb_grid = jnp.arange(bucket_sz, dtype=jnp.int32)[None, :]
                    is_pos_b = kb_grid[:, 0] < n_pos_big
                    is_act_b = kb_grid[:, 0] < (n_pos_big + n_neg_big)
                    pos_slot_b = kb_grid * bucket_sz + cb_grid
                    neg_slot_b = (kb_grid - n_pos_big) * bucket_sz + cb_grid
                    slot_val_b = jnp.where(
                        is_pos_b[:, None],
                        pos_slot_b < n_pos,
                        (kb_grid < (n_pos_big + n_neg_big)) & (neg_slot_b >= 0) & (neg_slot_b < n_neg),
                    )
                    g_idx_b = jnp.where(
                        is_pos_b[:, None],
                        pos_ord[jnp.clip(pos_slot_b, 0, B_tot - 1)],
                        neg_ord[jnp.clip(neg_slot_b, 0, B_tot - 1)],
                    )
                    mid_carry, _ = jax.lax.scan(_scan_bucket, init_carry, (is_act_b, is_pos_b, g_idx_b, slot_val_b))

                    K_sml_max = 2 * (bucket_sz // bucket_sml - 1)
                    ks_grid = jnp.arange(K_sml_max, dtype=jnp.int32)[:, None]
                    cs_grid = jnp.arange(bucket_sml, dtype=jnp.int32)[None, :]
                    is_pos_s = ks_grid[:, 0] < n_pos_sml
                    is_act_s = ks_grid[:, 0] < (n_pos_sml + n_neg_sml)
                    pos_slot_s = pos_rem_start + ks_grid * bucket_sml + cs_grid
                    neg_slot_s = neg_rem_start + (ks_grid - n_pos_sml) * bucket_sml + cs_grid
                    slot_val_s = jnp.where(
                        is_pos_s[:, None],
                        pos_slot_s < n_pos,
                        (ks_grid < (n_pos_sml + n_neg_sml)) & (neg_slot_s >= neg_rem_start) & (neg_slot_s < n_neg),
                    )
                    g_idx_s = jnp.where(
                        is_pos_s[:, None],
                        pos_ord[jnp.clip(pos_slot_s, 0, B_tot - 1)],
                        neg_ord[jnp.clip(neg_slot_s, 0, B_tot - 1)],
                    )
                    (grads_pos, grads_neg, loss, nt_act, ent_s, kl_s, msk_s, rho_s, rho2_s), _ = jax.lax.scan(
                        _scan_bucket, mid_carry, (is_act_s, is_pos_s, g_idx_s, slot_val_s)
                    )
                else:
                    K_max = B_tot // bucket_sz + 1
                    n_pos_ch = (n_pos + bucket_sz - 1) // bucket_sz
                    n_neg_ch = (n_neg + bucket_sz - 1) // bucket_sz
                    k_grid = jnp.arange(K_max, dtype=jnp.int32)[:, None]
                    c_grid = jnp.arange(bucket_sz, dtype=jnp.int32)[None, :]
                    is_pos_ch = k_grid[:, 0] < n_pos_ch
                    is_act_ch = k_grid[:, 0] < (n_pos_ch + n_neg_ch)
                    pos_slot = k_grid * bucket_sz + c_grid
                    neg_slot = (k_grid - n_pos_ch) * bucket_sz + c_grid
                    slot_valid = jnp.where(
                        is_pos_ch[:, None],
                        pos_slot < n_pos,
                        (k_grid < (n_pos_ch + n_neg_ch)) & (neg_slot >= 0) & (neg_slot < n_neg),
                    )
                    gather_idx = jnp.where(
                        is_pos_ch[:, None],
                        pos_ord[jnp.clip(pos_slot, 0, B_tot - 1)],
                        neg_ord[jnp.clip(neg_slot, 0, B_tot - 1)],
                    )
                    (grads_pos, grads_neg, loss, nt_act, ent_s, kl_s, msk_s, rho_s, rho2_s), _ = jax.lax.scan(
                        _scan_bucket, init_carry, (is_act_ch, is_pos_ch, gather_idx, slot_valid)
                    )

                nt_d = jnp.maximum(nt_act, jnp.float32(1.0))
                lengths = mask_sh_full.sum(axis=1).astype(jnp.float32)
                pos_b = adv_full > 0.0
                neg_b = adv_full < 0.0
                metrics = {
                    "pol_entropy": ent_s / nt_d,
                    "kl_samp_train": kl_s / nt_d,
                    "frac_masked": msk_s / nt_d,
                    "mean_rho": rho_s / nt_d,
                    "mean_rho2": rho2_s / nt_d,
                    "sequence_advantage_mean": adv_full.mean(),
                    "token_advantage_mean": (adv_full * lengths).sum() / n_tok_full,
                    "positive_advantage_count": pos_b.sum(),
                    "negative_advantage_count": neg_b.sum(),
                    "sign_active_chunks": (n_pos_ch + n_neg_ch).astype(jnp.float32),
                }
            else:
                (loss_pos, metrics), grads_pos = jax.value_and_grad(
                    lambda w: objective_for_batch(w, {**batch, "advantages": jnp.maximum(adv_full, 0.0)}),
                    has_aux=True,
                )(weights)
                (loss_neg, _), grads_neg = jax.value_and_grad(
                    lambda w: objective_for_batch(w, {**batch, "advantages": jnp.minimum(adv_full, 0.0)}),
                    has_aux=True,
                )(weights)
                loss = loss_pos + loss_neg

            # Zero-copy global gradient norm across both streams
            gn_sq = jnp.float32(0.0)
            for k_g in grads_pos:
                gp_k, gn_k = grads_pos[k_g], grads_neg[k_g]
                if optimizers.is_expert_key(k_g, gp_k):
                    gn_sq = gn_sq + jax.lax.scan(
                        lambda c, xs: (c + jnp.sum((xs[0].astype(jnp.float32) + xs[1].astype(jnp.float32)) ** 2), None),
                        jnp.float32(0.0),
                        (gp_k, gn_k),
                    )[0]
                else:
                    s_k = gp_k.astype(jnp.float32) + gn_k.astype(jnp.float32)
                    gn_sq = gn_sq + jnp.sum(s_k * s_k)
            grad_norm = jnp.sqrt(gn_sq)

            lr_mult = _lr_mult(opt_state["step"])
            lr_m = jnp.float32(float(cfg.opt.lr)) * lr_mult
            lr_a = jnp.float32(float(cfg.opt.lr_adamw)) * lr_mult
            if opt_name == "bodywash":
                weights, opt_state, extra_opt = optimizers.bodywash_step(
                    weights,
                    grads_pos,
                    grads_neg,
                    opt_state,
                    lr_muon=lr_m,
                    lr_adamw=lr_a,
                    kappa=kappa,
                    kappa_1d=kappa_1d,
                    conflict_mode=str(cfg.opt.conflict_mode),
                    post_polar_damping=bool(cfg.opt.post_polar_damping),
                    beta_muon=float(cfg.opt.beta_muon),
                    b1=float(cfg.opt.adam_b1),
                    b2=float(cfg.opt.adam_b2),
                    weight_decay=float(cfg.opt.weight_decay),
                    polar_steps=int(cfg.opt.polar_steps),
                )
            else:
                weights, opt_state, extra_opt = optimizers.pcgrad_step(
                    weights,
                    grads_pos,
                    grads_neg,
                    opt_state,
                    lr_muon=lr_m,
                    lr_adamw=lr_a,
                    beta_muon=float(cfg.opt.beta_muon),
                    b1=float(cfg.opt.adam_b1),
                    b2=float(cfg.opt.adam_b2),
                    weight_decay=float(cfg.opt.weight_decay),
                    polar_steps=int(cfg.opt.polar_steps),
                    symmetric=(opt_name == "sym_pcgrad"),
                )
            return weights, opt_state, {"loss": loss, "grad_norm": grad_norm, **extra_opt, **metrics}

        # Single-stream optimizers (Muon, AdamW, SGD)
        (loss, metrics), grads = jax.value_and_grad(objective_for_batch, has_aux=True)(weights, batch)
        grad_norm = optax.global_norm(grads)
        if opt_name == "muon":
            lr_mult = _lr_mult(opt_state["step"])
            weights, opt_state, extra_opt = optimizers.muon_step(
                weights,
                grads,
                opt_state,
                lr_muon=jnp.float32(float(cfg.opt.lr)) * lr_mult,
                lr_adamw=jnp.float32(float(cfg.opt.lr_adamw)) * lr_mult,
                beta_muon=float(cfg.opt.beta_muon),
                b1=float(cfg.opt.adam_b1),
                b2=float(cfg.opt.adam_b2),
                weight_decay=float(cfg.opt.weight_decay),
                polar_steps=int(cfg.opt.polar_steps),
            )
        else:
            updates, opt_state = optax_opt.update(grads, opt_state, weights)
            weights = optax.apply_updates(weights, updates)
            extra_opt = {}
        return weights, opt_state, {"loss": loss, "grad_norm": grad_norm, **extra_opt, **metrics}

    save_steps_set = {int(x) for x in re.findall(r"\d+", str(cfg.log.save_steps))}
    for _ in range(start_step):
        key, _ = jax.random.split(key)

    window_size = int(os.getenv("BW_WINDOW", "0"))
    pipeline = None
    if window_size > 0:
        from rlvr.runtime import RolloutPipeline

        pipeline = RolloutPipeline(
            cfg,
            model,
            sampler_mesh,
            token_sharding,
            dataset,
            env.rubric,
            sampler_forward,
            sampler_init_kv,
            window_size=window_size,
            slots=int(os.getenv("BW_SLOTS", "256")),
            prefix=int(os.getenv("BW_PREFIX", "128")),
            head_sharding=head_sharding,
        )

    peak_reward = 0.0
    collapse_steps = 0
    sampler_weights = None
    sampler_version = start_step

    for step in tqdm(range(start_step, int(cfg.stop.steps)), disable=jax.process_index() != 0):
        if step in save_steps_set and jax.process_index() == 0:
            models.save(model, run_dir / f"ckpt_step_{step}")

        wall_start = time.perf_counter()
        t_snap = 0.0
        if step % (int(cfg.sampler.staleness) + 1) == 0 or step == start_step:
            t0 = time.perf_counter()
            sampler_weights = sampler_snapshot(model.weights)
            sampler_version = step
            t_snap = time.perf_counter() - t0

        metrics = {}
        if (
            os.getenv("BW_SKIP_EVAL", "0") != "1"
            and eval_rows
            and (step % int(cfg.eval.every_steps) == 0 or step == start_step or step == int(cfg.stop.steps) - 1)
        ):
            if pipeline is not None:
                pipeline.finish_scoring()
            metrics["eval_reward"] = evaluate()

        t1 = time.perf_counter()
        if pipeline is None:
            rows = [dataset[(step * num_prompts + i) % len(dataset)] for i in range(num_prompts)]
            key, sample_key = jax.random.split(key)
            batch, vocab, rewards, stats = sample(
                rows, sampler_weights, sample_key, sampler_forward, cfg.sampler.vocab_logprobs
            )
        else:
            key, batch, rewards, stats = pipeline.take(step, key, sampler_weights, sampler_version)
            vocab = None
        t_sample = time.perf_counter() - t1

        advantages, baselines = losses.compute_advantages(rewards, group_size, cfg.rl.reward_mode)
        batch["advantages"] = jax.device_put(advantages, NamedSharding(trainer_mesh, P("data")))
        if int(cfg.sampler.staleness) == 0:
            sampler_weights = None
        if vocab is not None:
            batch["sampling_vocab_logprobs"] = reshard(vocab, NamedSharding(trainer_mesh, P("data", None, "model")))
            del vocab

        t2 = time.perf_counter()
        for _ in range(int(cfg.rl.inner_epochs)):
            model.weights, opt_state, opt_metrics = optimize(model.weights, opt_state, batch)
        metrics["t_snap_s"] = round(t_snap, 2)
        metrics["t_sample_s"] = round(t_sample, 2)
        metrics["t_opt_s"] = round(time.perf_counter() - t2, 2)
        del batch

        stats["wall_s"] = time.perf_counter() - wall_start
        reward = float(rewards.mean())
        peak_reward = max(peak_reward, reward)
        if float(cfg.stop.collapse) > 0.0 and reward < float(cfg.stop.collapse) * peak_reward:
            collapse_steps += 1
        else:
            collapse_steps = 0

        utils.log_metrics(
            step,
            {
                "reward": reward,
                "frac_nonzero_advantage": float((advantages != 0).mean()),
                "baseline_01_mean": float(0.5 * (baselines.mean() + 1.0)),
                **stats,
                **opt_metrics,
                **metrics,
            },
            run_dir,
            use_wandb=use_wandb,
        )
        if float(cfg.stop.collapse) > 0.0 and collapse_steps == 10:
            print(f"Reward collapsed below {cfg.stop.collapse}x peak; stopping.", flush=True)
            break

    if pipeline is not None:
        pipeline.close()
    if bool(cfg.log.save_model) and jax.process_index() == 0:
        models.save(model, run_dir / "final_model")
    if use_wandb and jax.process_index() == 0:
        import wandb

        wandb.finish()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.set_start_method("spawn", force=True)
    train(utils.parse_cfg(DEFAULT_CFG))
