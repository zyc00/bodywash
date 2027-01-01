"""REINFORCE with importance-sampling corrections and optional Score Centering.

Every importance-sampling correction is REINFORCE with a detached weight ``w(r)``
on the trainer-to-sampler probability ratio ``r = p / q``, per token or per
sequence. Score Centering (``score_center=True``) subtracts the expected score
under the effective sampling mass ``q * w`` to cancel off-policy drift and
composes with any token-level ratio correction.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

sg = jax.lax.stop_gradient

# (solved, unsolved) reward scale; group_centered subtracts each prompt's mean
REWARD_MODES = {
    "plus_minus": (1.0, -1.0),
    "plus_zero": (1.0, 0.0),
    "zero_minus": (0.0, -1.0),
    "group_centered": (1.0, -1.0),
}

DUAL_CLIP = 3.0  # PPO dual-clip ratio bound for negative advantages


def compute_advantages(rewards, group_size: int, reward_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(advantages, baselines)`` on the ``(-1, +1)`` reward scale."""
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")
    solved, unsolved = REWARD_MODES[reward_mode]
    mapped = np.where(np.asarray(rewards) > 0, solved, unsolved).astype(np.float32)
    baselines = np.zeros_like(mapped)
    if reward_mode == "group_centered":
        groups = mapped.reshape(-1, group_size)
        mapped = groups.reshape(-1)
        baselines = np.broadcast_to(groups.mean(1, keepdims=True), groups.shape).reshape(-1).copy()
    return mapped - baselines, baselines


class ISCorrection(NamedTuple):
    """Importance-sampling correction specification (covers TIS, MIS, PPO, DAPO, GSPO, DPPO)."""

    level: str = "token"   # token | seq_mean | seq_sum
    stat: str = "ratio"    # ratio | tv
    low: float = 0.0       # lower bound on r
    high: float = math.inf # upper bound on r (or TV delta when stat="tv")
    outside: str = "drop"  # clamp | drop
    sign: str = "both"     # both | neg | pos | ppo

    def check(self) -> ISCorrection:
        choices = dict(
            level=("token", "seq_mean", "seq_sum"),
            stat=("ratio", "tv"),
            outside=("clamp", "drop"),
            sign=("both", "neg", "pos", "ppo"),
        )
        for field, allowed in choices.items():
            if getattr(self, field) not in allowed:
                raise ValueError(f"rl.is.{field} must be one of {allowed}, got {getattr(self, field)!r}")
        if self.stat != "ratio" and self.level == "seq_sum":
            raise ValueError("seq_sum requires stat='ratio'")
        return self


def log_mass(log_p, log_q, positive, c: ISCorrection | None, tv=None):
    """Return ``log(q * w(p / q))``: effective sampling mass in log space."""
    if c is None:
        return log_q
    lo = log_q + math.log(c.low) if c.low > 0 else -math.inf
    hi = log_q + math.log(c.high) if c.high < math.inf else math.inf
    if c.stat == "tv":
        in_band = tv <= c.high
        if c.sign == "ppo":
            in_band |= jnp.where(positive, log_p <= log_q, log_p >= log_q)
    elif c.sign == "ppo":
        in_band = jnp.where(
            positive,
            log_p <= hi,
            (log_p >= lo) & (log_p <= log_q + math.log(DUAL_CLIP)),
        )
    else:
        in_band = (log_p >= lo) & (log_p <= hi)
    log_m = jnp.where(in_band, log_p, jnp.clip(log_p, lo, hi) if c.outside == "clamp" else -jnp.inf)
    if c.sign == "neg":
        log_m = jnp.where(positive, log_q, log_m)
    if c.sign == "pos":
        log_m = jnp.where(positive, log_m, log_q)
    return log_m


def is_weight(log_ratio, positive, c: ISCorrection | None, tv=None):
    """Detached IS weight ``w(r)``, with ``r = exp(log_ratio)`` clipped to ``e^±20``."""
    return sg(jnp.exp(log_mass(jnp.clip(log_ratio, -20.0, 20.0), 0.0, positive, c, tv)))


def take_vocab(logp, ids):
    """``take_along_axis`` over a ``[B, C, V]`` vocab axis that may be TP-sharded."""
    spec = jax.typeof(logp).sharding.spec
    if spec[-1] is None:
        return jnp.take_along_axis(logp, ids, -1)
    b = jnp.arange(ids.shape[0])[:, None, None]
    c = jnp.arange(ids.shape[1])[None, :, None]
    return logp.at[b, c, ids].get(out_sharding=P(*spec[:-1], None))


def loss_fn_rl(
    hidden,
    head,
    batch,
    correction: ISCorrection | None = None,
    score_center: bool = False,
    chunk: int = 128,
    length_weight_power: int = 0,
):
    """Chunked, rematerialized REINFORCE loss with optional IS correction and Score Centering.

    Args:
        hidden: Pre-head activations ``[B, T, D]``.
        head: Callable mapping ``[B, C, D] -> [B, C, V]`` logits.
        batch: Dict with ``tokens``, ``mask``, ``advantages``, ``sampling_token_logprobs``,
            and (when ``score_center=True``) either ``sampling_vocab_logprobs`` or
            ``center_ids`` / ``center_logprobs``.
        correction: Optional ``ISCorrection`` specification.
        score_center: If True, subtract expected score under effective sampling mass.
        chunk: Sequence chunk size for rematerialized vocab log-softmax.
        length_weight_power: Per-token ``L^p`` weighting (``-1``, ``0``, or ``1``).
    """
    if length_weight_power not in (-1, 0, 1):
        raise ValueError("length_weight_power must be -1, 0, or 1")
    c = correction
    token_c = c if c and c.level == "token" else None
    seq_c = c if c and c.level != "token" else None
    full = "sampling_vocab_logprobs" in batch
    if score_center:
        if not (full or "center_ids" in batch):
            raise ValueError("score_center=True requires sampler vocabulary logprobs")
        if c and c.stat != "ratio":
            raise ValueError("score_center composes only with stat='ratio'")

    targets = jnp.roll(batch["tokens"], -1, axis=1)
    mask = jnp.roll(batch["mask"], -1, axis=1).at[:, -1].set(False)
    positive = batch["advantages"][:, None] >= 0
    seq_len = targets.shape[1]
    chunk = next(n for n in range(min(chunk, seq_len), 0, -1) if seq_len % n == 0)
    sampler_keys = ("sampling_token_logprobs", "sampling_vocab_logprobs", "center_ids", "center_logprobs")
    per_token = {"hidden": hidden, "targets": targets, "mask": mask} | {
        k: batch[k] for k in sampler_keys if k in batch
    }

    def chunk_sums(start):
        b = {k: jax.lax.dynamic_slice_in_dim(v, start, chunk, axis=1) for k, v in per_token.items()}
        logp_vocab = jax.nn.log_softmax(head(b["hidden"]).astype(jnp.float32))
        logp = take_vocab(logp_vocab, b["targets"][..., None])[..., 0]
        logq = b["sampling_token_logprobs"]
        tv = sg(jnp.abs(jnp.exp(logq) - jnp.exp(logp)))
        w = is_weight(logp - logq, positive, token_c, tv)
        rho_raw = sg(jnp.exp(jnp.clip(logp - logq, -15.0, 15.0)))
        plogp = sg((jnp.exp(logp_vocab) * logp_vocab).sum(-1))
        terms = {
            "score": w * logp,
            "sampled_logp": logp,
            "entropy": -plogp,
            "kl_samp_train": sg(logq - logp),
            "masked": w == 0,
            "tv": tv,
            "rho": rho_raw,
            "rho2": rho_raw * rho_raw,
        }
        if score_center and full:
            logq_vocab = b["sampling_vocab_logprobs"].astype(jnp.float32)
            mass = jnp.exp(log_mass(logp_vocab, logq_vocab, positive[..., None], token_c))
            terms["score"] -= (sg(mass) * logp_vocab).sum(-1)
        if "center_ids" in b:
            logp_head, logq_head = take_vocab(logp_vocab, b["center_ids"]), b["center_logprobs"]
            p_head, q_head = sg(jnp.exp(logp_head)), jnp.exp(logq_head)
            q_tail = 1.0 - q_head.sum(-1)
            rho = jnp.maximum(q_tail, 0.0) / jnp.maximum(1.0 - p_head.sum(-1), 1e-6)
            terms["kl_head"] = sg(
                (q_head * (logq_head - logp_head)).sum(-1) + q_tail * jnp.log(jnp.maximum(rho, 1e-9))
            )
            if score_center and not full:
                alpha = jnp.exp(log_mass(0.0, jnp.log(rho), positive, token_c))
                mass = jnp.exp(log_mass(logp_head, logq_head, positive[..., None], token_c))
                residual = mass - alpha[..., None] * p_head
                terms["score"] -= (sg(residual) * logp_head).sum(-1) + sg(alpha * plogp)
        return {k: (v * b["mask"]).sum(-1) for k, v in terms.items()}

    chunks = jax.lax.map(jax.checkpoint(chunk_sums), jnp.arange(0, seq_len, chunk))
    sums = {k: v.sum(0) for k, v in chunks.items()}

    n_tokens = jnp.maximum(mask.sum(), 1)
    advantages = batch["advantages"]
    frac_masked = sums["masked"].sum() / n_tokens
    if seq_c:
        seq_tokens = jnp.maximum(mask.sum(1), 1)
        log_ratio = -sums["kl_samp_train"]
        if seq_c.level == "seq_mean":
            log_ratio = log_ratio / seq_tokens
        w = is_weight(log_ratio, advantages >= 0, seq_c, sums["tv"] / seq_tokens)
        advantages = advantages * w
        frac_masked = (w == 0).mean()

    lengths = mask.sum(1).astype(jnp.float32)
    rollout_mass = (
        jnp.ones_like(lengths) if length_weight_power == -1 else lengths ** (length_weight_power + 1)
    )
    token_weight = rollout_mass / jnp.maximum(lengths, 1)
    normalizer = jnp.maximum(rollout_mass.sum(), 1)
    loss = -(advantages * token_weight * sums["score"]).sum() / normalizer

    metrics = {k: sums[k].sum() / n_tokens for k in ("entropy", "kl_samp_train", "kl_head") if k in sums}
    metrics["pol_entropy"] = metrics.pop("entropy")
    metrics["mean_rho"] = sums["rho"].sum() / n_tokens
    metrics["mean_rho2"] = sums["rho2"].sum() / n_tokens
    metrics |= {
        "frac_masked": frac_masked,
        "token_advantage_mean": sg((advantages * lengths).sum() / n_tokens),
        "sequence_advantage_mean": advantages.mean(),
        "positive_advantage_count": (advantages > 0).sum(),
        "negative_advantage_count": (advantages < 0).sum(),
        "positive_advantage_mean_length": jnp.where(advantages > 0, lengths, 0).sum()
        / jnp.maximum((advantages > 0).sum(), 1),
        "negative_advantage_mean_length": jnp.where(advantages < 0, lengths, 0).sum()
        / jnp.maximum((advantages < 0).sum(), 1),
    }
    return loss, metrics
