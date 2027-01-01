"""Optional windowed rollout prefetch pipeline and multi-process verifier pool."""

from __future__ import annotations

import multiprocessing
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from time import perf_counter

import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P, reshard

from rlvr import rollout
from rlvr.models import sampling


def _warm_math_worker():
    import rlvr.envs.intellect_math  # noqa: F401

    return True


def parallel_verify(rubric, workers: int):
    """Replace the single-worker math verifier pool with ``workers`` spawned processes."""
    from verifiers.utils.thread_utils import register_executor, unregister_executor

    from rlvr.envs.intellect_math import BoundedMathRubric

    if isinstance(rubric, BoundedMathRubric):
        if workers <= 1:
            return None
        unregister_executor(rubric.executor_name)
        rubric.executor.shutdown(wait=True)
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        rubric.executor = pool
        register_executor(rubric.executor_name, pool, scaling_fn=lambda _: workers)
        return [pool.submit(_warm_math_worker) for _ in range(workers)]
    for sub in getattr(rubric, "rubrics", ()):
        parallel_verify(sub, workers)
    return None


def steps_available(step: int, stop: int, period: int, window: int) -> int:
    return min(window, stop - step, period - step % period)


def _score(rubric, rows, texts, group: int):
    t0 = perf_counter()
    rewards = rollout.score(rubric, rows, texts, group)
    return rewards, perf_counter() - t0


class RolloutPipeline:
    """Prefetch rollouts for the active stale weight version with overlapped CPU scoring."""

    def __init__(
        self,
        cfg,
        model,
        mesh,
        token_sharding,
        dataset,
        rubric,
        forward,
        init_kv,
        window_size: int,
        slots: int,
        prefix: int,
        head_sharding=None,
    ):
        g = cfg.rl.group_size
        sc_pipe = os.environ.get("BW_SC_PIPELINE", "0") == "1"
        vocab_lp = cfg.sampler.vocab_logprobs
        self.logprobs_topk = int(vocab_lp) if isinstance(vocab_lp, int) and vocab_lp > 0 else 0
        self.head_sharding = head_sharding
        self.sc_pipe = sc_pipe

        if sc_pipe and self.logprobs_topk > 0 and head_sharding is None:
            raise ValueError("BW_SC_PIPELINE=1 with top-k logprobs requires head_sharding")
        if (not sc_pipe) and ((vocab_lp is not None and vocab_lp != 0) or cfg.rl.sc):
            raise ValueError("Set BW_SC_PIPELINE=1 to use windowed prefetch with Score Centering")
        if window_size < 1 or cfg.sampler.staleness < 0:
            raise ValueError("Invalid window_size or staleness")
        if (not sc_pipe) and window_size > 1 and (
            mesh.shape["data"] != 1
            or slots % g != 0
            or not 0 < slots <= cfg.rl.num_prompts * g * window_size
            or not 0 <= prefix < cfg.rl.seq_len
        ):
            raise ValueError("Windowed rollout requires one TP group, slots divisible by group_size, and prefix < seq_len")

        self.model = model
        self.cfg = cfg
        self.mesh = mesh
        self.sharding = token_sharding
        self.dataset = dataset
        self.rubric = rubric
        self.forward = forward
        self.init_kv = init_kv
        self.window = window_size
        self.slots = slots
        self.prefix = prefix
        self.sc_window = bool(
            sc_pipe
            and window_size > 1
            and os.environ.get("BW_SC_WINDOW", "1") == "1"
            and mesh.shape["data"] == 1
            and slots % g == 0
            and 0 < slots <= cfg.rl.num_prompts * g * window_size
            and 0 <= prefix < cfg.rl.seq_len
        )
        self.queue: deque = deque()
        self.cpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="score")

    def close(self):
        self.cpu.shutdown(wait=True, cancel_futures=True)

    def finish_scoring(self):
        for _, _, _, future, _ in self.queue:
            future.result()

    def _fill(self, first: int, count: int, key, weights, version: int):
        start = perf_counter()
        cfg = self.cfg
        prompts, g, width = cfg.rl.num_prompts, cfg.rl.group_size, cfg.rl.seq_len
        b = prompts * g
        rows = [
            self.dataset[(first * prompts + i) % len(self.dataset)]
            for i in range(prompts * count)
        ]
        tokens, lengths = rollout.prompt_buffer(rows, self.model.tokenizer, width, cfg.env.prompt_format)
        tokens, lengths = np.repeat(tokens, g, 0), np.repeat(lengths, g, 0)
        keys = []
        for _ in range(count):
            key, k = jax.random.split(key)
            keys.append(k)

        with jax.set_mesh(self.mesh):
            if self.sc_pipe and self.sc_window:
                from rlvr.models.window import sample_window

                pad = (self.window - count) * b
                buf = np.pad(tokens, ((0, pad), (0, 0)), constant_values=self.model.tokenizer.pad_token_id)
                lens = np.pad(lengths, (0, pad), constant_values=1)
                keys.extend([keys[-1]] * (self.window - count))
                keys = [jax.device_put(k, NamedSharding(self.mesh, P())) for k in keys]
                if self.logprobs_topk > 0:
                    tok, lp, rounds, head_lp, head_ids = sample_window(
                        keys,
                        self.model,
                        weights,
                        buf,
                        lens,
                        b * count,
                        forward=self.forward,
                        init_kv=self.init_kv,
                        slots=self.slots,
                        group=g,
                        prefix=self.prefix,
                        logprobs_topk=self.logprobs_topk,
                    )
                    host_hlp = np.asarray(head_lp)[: count * b]
                    host_hids = np.asarray(head_ids)[: count * b]
                else:
                    tok, lp, rounds = sample_window(
                        keys,
                        self.model,
                        weights,
                        buf,
                        lens,
                        b * count,
                        forward=self.forward,
                        init_kv=self.init_kv,
                        slots=self.slots,
                        group=g,
                        prefix=self.prefix,
                    )
                    host_hlp = host_hids = None
                host = np.asarray(tok)[: count * b]
                host_lp = np.asarray(lp)[: count * b]
                parts = [
                    (
                        host[i * b : (i + 1) * b],
                        host_lp[i * b : (i + 1) * b],
                        host_hids[i * b : (i + 1) * b] if host_hids is not None else None,
                        host_hlp[i * b : (i + 1) * b] if host_hlp is not None else None,
                    )
                    for i in range(count)
                ]
            elif self.sc_pipe:
                pad = (self.window - count) * b
                if pad > 0:
                    reps = (self.window + count - 1) // count
                    buf = np.tile(tokens, (reps, 1))[: self.window * b]
                    lens = np.tile(lengths, (reps,))[: self.window * b]
                else:
                    buf, lens = tokens, lengths
                tok, lp, _, head_lp, head_ids = sampling.generate(
                    keys[0],
                    self.model,
                    weights,
                    self.forward,
                    self.init_kv,
                    buf,
                    lens,
                    logprobs_dtype=None,
                    logprobs_topk=self.logprobs_topk,
                )
                rounds = 0
                host = np.asarray(tok)[: count * b]
                host_lp = np.asarray(lp)[: count * b]
                host_hlp = np.asarray(head_lp)[: count * b] if self.logprobs_topk > 0 else None
                host_hids = np.asarray(head_ids)[: count * b] if self.logprobs_topk > 0 else None
                parts = [
                    (
                        host[i * b : (i + 1) * b],
                        host_lp[i * b : (i + 1) * b],
                        host_hids[i * b : (i + 1) * b] if host_hids is not None else None,
                        host_hlp[i * b : (i + 1) * b] if host_hlp is not None else None,
                    )
                    for i in range(count)
                ]
            elif self.window == 1:
                tok, lp, _, _, _ = sampling.generate(
                    keys[0], self.model, weights, self.forward, self.init_kv, tokens, lengths
                )
                rounds = 0
                host = np.asarray(tok)[: count * b]
                parts = [(tok[i * b : (i + 1) * b], lp[i * b : (i + 1) * b], None, None) for i in range(count)]
            else:
                from rlvr.models.window import sample_window

                pad = (self.window - count) * b
                buf = np.pad(tokens, ((0, pad), (0, 0)), constant_values=self.model.tokenizer.pad_token_id)
                lens = np.pad(lengths, (0, pad), constant_values=1)
                keys.extend([keys[-1]] * (self.window - count))
                keys = [jax.device_put(k, NamedSharding(self.mesh, P())) for k in keys]
                tok, lp, rounds = sample_window(
                    keys,
                    self.model,
                    weights,
                    buf,
                    lens,
                    b * count,
                    forward=self.forward,
                    init_kv=self.init_kv,
                    slots=self.slots,
                    group=g,
                    prefix=self.prefix,
                )
                host = np.asarray(tok)[: count * b]
                parts = [(tok[i * b : (i + 1) * b], lp[i * b : (i + 1) * b], None, None) for i in range(count)]

        gen_s = (perf_counter() - start) / count
        mask, comp_lens, texts = rollout.completions(host, lengths, self.model.tokenizer)
        for i, (tokens_i, logp_i, hids_i, hlp_i) in enumerate(parts):
            sl = slice(i * b, (i + 1) * b)
            if self.sc_pipe:
                batch = {
                    "tokens": tokens_i,
                    "mask": mask[sl],
                    "sampling_token_logprobs": logp_i,
                }
                if hids_i is not None:
                    batch["center_ids"] = hids_i
                    batch["center_logprobs"] = hlp_i
            else:
                batch = {
                    "tokens": reshard(tokens_i, self.sharding),
                    "mask": jax.device_put(mask[sl], self.sharding),
                    "sampling_token_logprobs": reshard(logp_i, self.sharding),
                }
            repeated = [
                {**r, "example_id": j}
                for j, r in enumerate(rows[i * prompts : (i + 1) * prompts])
                for _ in range(g)
            ]
            future = self.cpu.submit(_score, self.rubric, repeated, texts[sl], g)
            trunc = (lengths[sl] + comp_lens[sl] >= width) & (
                host[sl, -1] != self.model.tokenizer.eos_token_id
            )
            stats = {
                "mean_completion_len": comp_lens[sl].mean(),
                "frac_truncated": trunc.mean(),
                "gen_s": gen_s,
                "window_batches": count,
                "decode_rounds": int(rounds),
                "sampler_version": version,
            }
            self.queue.append((first + i, version, batch, future, stats))
        return key

    def take(self, step: int, key, weights, version: int):
        period = int(self.cfg.sampler.staleness) + 1
        stop = int(self.cfg.stop.steps)
        n = steps_available(step, stop, period, self.window if self.window > 1 else 2)
        if not self.queue:
            key = self._fill(step, min(n, self.window), key, weights, version)
        if self.window == 1 and len(self.queue) < n:
            key = self._fill(step + 1, 1, key, weights, version)
        i, v, batch, future, stats = self.queue.popleft()
        if self.sc_pipe and isinstance(batch["tokens"], np.ndarray):
            dev_batch = {
                "tokens": jax.device_put(batch["tokens"], self.sharding),
                "mask": jax.device_put(batch["mask"], self.sharding),
                "sampling_token_logprobs": jax.device_put(batch["sampling_token_logprobs"], self.sharding),
            }
            if "center_ids" in batch:
                dev_batch["center_ids"] = jax.device_put(batch["center_ids"], self.head_sharding)
                dev_batch["center_logprobs"] = jax.device_put(batch["center_logprobs"], self.head_sharding)
            batch = dev_batch
        if (i, v) != (step, version):
            raise RuntimeError(f"Rollout mismatch: got {(i, v)}, expected {(step, version)}")
        wait = perf_counter()
        rewards, stats["score_s"] = future.result()
        stats["wait_s"] = perf_counter() - wait
        return key, batch, rewards, stats
