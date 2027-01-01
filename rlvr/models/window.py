"""Bounded continuous decoding for a single data shard with tensor parallelism.

Each request keeps its own token/logprob row. A decode slot retains only a KV
cache. Refill a finished slot at position 0, masking the prior occupant's KV
suffix. The first cohort can start from batched, shared prompt prefixes.

Optionally collects exact distributed per-token top-k logprobs (for Score
Centering) via an amortized chunked ring buffer and shard-local scatter,
matching models/topk.py bit-for-bit at every completion position.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard

TOPK_CHUNK = 8


class State(NamedTuple):
    ids: jax.Array
    pos: jax.Array
    frontier: jax.Array
    tokens: jax.Array
    logp: jax.Array
    kv: list
    rounds: jax.Array


class TopKCarry(NamedTuple):
    ring: jax.Array
    ring_w: jax.Array
    ring_l: jax.Array
    head_lp: jax.Array
    head_ids: jax.Array


class StateTopK(NamedTuple):
    ids: jax.Array
    pos: jax.Array
    frontier: jax.Array
    tokens: jax.Array
    logp: jax.Array
    kv: list
    rounds: jax.Array
    topk: TopKCarry


def _replicated(x):
    return reshard(x, P())


def _flush_topk(ring, ring_w, ring_l, head_lp, head_ids, valid_steps):
    """Exact distributed top-k over TOPK_CHUNK buffered decode rounds + shard-local scatter."""
    n_rows = head_lp.shape[0]
    k = head_lp.shape[-1]

    def local_topk(block):
        vals, ids = jax.lax.top_k(block, k, is_stable=False)
        return vals, ids + jax.lax.axis_index("model") * block.shape[-1]

    spec = P(None, None, "model")
    vals, ids = jax.shard_map(local_topk, in_specs=spec, out_specs=(spec, spec))(ring)
    # Reshard across decode slots so each GPU runs global top-k on slots/tp rows in parallel.
    slot_spec = P(None, "model", None)
    vals, ids = reshard(vals, slot_spec), reshard(ids, slot_spec)
    top_lp, idx = jax.lax.top_k(vals, k, is_stable=False)
    top_ids = jnp.take_along_axis(ids, idx, axis=-1)

    step_ok = jnp.arange(TOPK_CHUNK, dtype=jnp.int32)[:, None] < valid_steps
    w = _replicated(jnp.where(step_ok, ring_w, n_rows).reshape((-1,)))
    l = _replicated(ring_l.reshape((-1,)))
    flat_lp = _replicated(top_lp).reshape((-1, k))
    flat_ids = _replicated(top_ids).reshape((-1, k))

    def local_scatter(h_lp, h_ids, w_all, l_all, v_lp, v_ids):
        local_n = h_lp.shape[0]
        lo = jax.lax.axis_index("model") * local_n
        local_w = w_all - lo
        in_range = (local_w >= 0) & (local_w < local_n)
        safe_w = jnp.where(in_range, local_w, local_n)
        return (
            h_lp.at[safe_w, l_all].set(v_lp, mode="drop"),
            h_ids.at[safe_w, l_all].set(v_ids, mode="drop"),
        )

    rows_spec = P("model", None, None)
    rep_spec = P()
    return jax.shard_map(
        local_scatter,
        in_specs=(rows_spec, rows_spec, rep_spec, rep_spec, rep_spec, rep_spec),
        out_specs=(rows_spec, rows_spec),
    )(head_lp, head_ids, w, l, flat_lp, flat_ids)


@partial(
    jax.jit,
    static_argnames=(
        "forward",
        "init_kv",
        "slots",
        "group",
        "prefix",
        "vocab_size",
        "logprobs_topk",
    ),
)
def decode(
    keys,
    weights,
    tokens,
    lengths,
    count,
    eos,
    *,
    forward,
    init_kv,
    slots,
    group,
    prefix,
    vocab_size=0,
    logprobs_topk=0,
):
    n, width = tokens.shape
    if not (0 < slots <= n and slots % group == 0 and 0 <= prefix < width):
        raise ValueError("invalid window size, group or prefill length")
    # 'data' has size 1. Keep the output table replicated across TP ranks.
    ids = jnp.arange(slots, dtype=jnp.int32)
    tok = _replicated(tokens)
    lens = _replicated(lengths)
    pos = jnp.zeros_like(ids)
    if prefix:
        first = tok[:slots:group, :prefix]
        start = jnp.minimum(lens[:slots] - 1, prefix)
        live = (jnp.arange(prefix)[None, :] < start[::group, None]) & (
            ids[::group, None] < count
        )
        _, cache = forward(
            reshard(first, P("data", None)),
            weights,
            init_kv(slots // group, prefix),
            reshard(jnp.zeros((slots // group, 1), jnp.int32), P("data", None)),
            live=reshard(live, P("data", None)),
            logits=False,
        )
        if isinstance(cache[0], tuple):
            kv = [
                (
                    jnp.pad(
                        jnp.repeat(
                            kc, group, axis=0, out_sharding=P("data", "model", None, None)
                        ),
                        ((0, 0), (0, 0), (0, width - prefix), (0, 0)),
                    ),
                    jnp.pad(
                        jnp.repeat(
                            vc, group, axis=0, out_sharding=P("data", "model", None, None)
                        ),
                        ((0, 0), (0, 0), (0, width - prefix), (0, 0)),
                    ),
                )
                for kc, vc in cache
            ]
        else:
            kv = [
                jnp.pad(
                    jnp.repeat(
                        c, group, axis=1, out_sharding=P(None, "data", None, "model", None)
                    ),
                    ((0, 0), (0, 0), (0, width - prefix), (0, 0), (0, 0)),
                )
                for c in cache
            ]
        pos = start
    else:
        kv = init_kv(slots, width)

    if logprobs_topk == 0:
        st = State(
            ids,
            pos,
            jnp.int32(slots),
            tok,
            jnp.zeros((n, width), jnp.float32),
            kv,
            jnp.int32(0),
        )

        def one(s):
            active = s.ids < count
            row = jnp.minimum(s.ids, n - 1)

            def draw(k, p, logits):
                return jax.random.categorical(jax.random.fold_in(k, p), logits).astype(
                    jnp.int32
                )

            loc = s.pos
            cur = s.tokens[row, loc]
            logits, kv = forward(
                reshard(cur[:, None], P("data", None)),
                weights,
                s.kv,
                reshard(loc[:, None], P("data", None)),
                live=reshard(active[:, None], P("data", None)),
            )
            logits = reshard(logits[:, 0].astype(jnp.float32), P(None, "model"))
            sampled = _replicated(jax.vmap(draw)(keys[row], loc, logits))
            generating = loc + 1 >= lens[row]
            nxt = jnp.where(generating, sampled, s.tokens[row, loc + 1])
            target = reshard(
                jax.nn.one_hot(nxt, logits.shape[-1], dtype=jnp.float32), P(None, "model")
            )
            lp = _replicated((target * jax.nn.log_softmax(logits)).sum(-1))
            write = jnp.where(active, s.ids, n)
            tokens = s.tokens.at[write, loc + 1].set(nxt, mode="drop")
            logp = s.logp.at[write, loc].set(lp, mode="drop")
            end = active & (((nxt == eos) & generating) | (loc + 2 >= width))
            rank = jnp.cumsum(end.astype(jnp.int32))
            assigned = jnp.where(end, s.frontier + rank - 1, s.ids)
            pos = jnp.where(end | ~active, 0, loc + 1)
            return State(
                assigned, pos, s.frontier + rank[-1], tokens, logp, kv, s.rounds + 1
            )

        out = jax.lax.while_loop(lambda s: jnp.any(s.ids < count), one, st)
        return out.tokens, out.logp, out.rounds

    # Exact distributed top-k path for Score Centering
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive when logprobs_topk > 0")
    rows_spec = P("model", None, None)
    tk_init = TopKCarry(
        ring=jnp.zeros((TOPK_CHUNK, slots, vocab_size), jnp.float32, out_sharding=P(None, None, "model")),
        ring_w=jnp.full((TOPK_CHUNK, slots), n, dtype=jnp.int32, out_sharding=P()),
        ring_l=jnp.zeros((TOPK_CHUNK, slots), dtype=jnp.int32, out_sharding=P()),
        head_lp=jnp.zeros((n, width, logprobs_topk), jnp.float32, out_sharding=rows_spec),
        head_ids=jnp.zeros((n, width, logprobs_topk), jnp.int32, out_sharding=rows_spec),
    )
    st = StateTopK(
        ids,
        pos,
        jnp.int32(slots),
        tok,
        jnp.zeros((n, width), jnp.float32),
        kv,
        jnp.int32(0),
        tk_init,
    )

    def one_topk(s):
        active = s.ids < count
        row = jnp.minimum(s.ids, n - 1)

        def draw(k, p, logits):
            return jax.random.categorical(jax.random.fold_in(k, p), logits).astype(
                jnp.int32
            )

        loc = s.pos
        cur = s.tokens[row, loc]
        logits, kv = forward(
            reshard(cur[:, None], P("data", None)),
            weights,
            s.kv,
            reshard(loc[:, None], P("data", None)),
            live=reshard(active[:, None], P("data", None)),
        )
        logits = reshard(logits[:, 0].astype(jnp.float32), P(None, "model"))
        logprobs = reshard(jax.nn.log_softmax(logits), P(None, "model"))
        sampled = _replicated(jax.vmap(draw)(keys[row], loc, logits))
        generating = loc + 1 >= lens[row]
        nxt = jnp.where(generating, sampled, s.tokens[row, loc + 1])
        target = reshard(
            jax.nn.one_hot(nxt, logits.shape[-1], dtype=jnp.float32), P(None, "model")
        )
        lp = _replicated((target * logprobs).sum(-1))
        write = jnp.where(active, s.ids, n)
        tokens = s.tokens.at[write, loc + 1].set(nxt, mode="drop")
        logp = s.logp.at[write, loc].set(lp, mode="drop")

        # Buffer into chunked ring and flush exact top-k every TOPK_CHUNK rounds
        c_idx = s.rounds % TOPK_CHUNK
        ring = s.topk.ring.at[c_idx].set(logprobs)
        ring_w = s.topk.ring_w.at[c_idx].set(write)
        ring_l = s.topk.ring_l.at[c_idx].set(loc)
        head_lp, head_ids = jax.lax.cond(
            (s.rounds + 1) % TOPK_CHUNK == 0,
            lambda: _flush_topk(
                ring, ring_w, ring_l, s.topk.head_lp, s.topk.head_ids, jnp.int32(TOPK_CHUNK)
            ),
            lambda: (s.topk.head_lp, s.topk.head_ids),
        )
        topk_next = TopKCarry(ring, ring_w, ring_l, head_lp, head_ids)

        end = active & (((nxt == eos) & generating) | (loc + 2 >= width))
        rank = jnp.cumsum(end.astype(jnp.int32))
        assigned = jnp.where(end, s.frontier + rank - 1, s.ids)
        pos = jnp.where(end | ~active, 0, loc + 1)
        return StateTopK(
            assigned, pos, s.frontier + rank[-1], tokens, logp, kv, s.rounds + 1, topk_next
        )

    out = jax.lax.while_loop(lambda s: jnp.any(s.ids < count), one_topk, st)
    rem = out.rounds % TOPK_CHUNK
    head_lp, head_ids = jax.lax.cond(
        rem > 0,
        lambda: _flush_topk(
            out.topk.ring, out.topk.ring_w, out.topk.ring_l, out.topk.head_lp, out.topk.head_ids, rem
        ),
        lambda: (out.topk.head_lp, out.topk.head_ids),
    )
    return out.tokens, out.logp, out.rounds, head_lp, head_ids


def sample_window(
    keys,
    model,
    weights,
    tokens,
    lengths,
    count,
    *,
    forward,
    init_kv,
    slots,
    group,
    prefix,
    logprobs_topk=0,
):
    n, width = tokens.shape
    if not 0 < count <= n or count % group or width < 2:
        raise ValueError("a window needs whole nonempty prompt groups")
    if min(lengths[:count]) < 1 or max(lengths[:count]) > width:
        raise ValueError("prompt length outside token buffer")
    per_batch = n // len(keys)
    if n != per_batch * len(keys):
        raise ValueError("window needs equal rollout batches")
    streams = jax.vmap(lambda k: jax.random.split(k, per_batch))(
        jnp.stack(keys)
    ).reshape((n,))
    return decode(
        _replicated(streams),
        weights,
        _replicated(jnp.asarray(tokens)),
        _replicated(jnp.asarray(lengths)),
        jnp.int32(count),
        jnp.int32(model.tokenizer.eos_token_id),
        forward=forward,
        init_kv=init_kv,
        slots=slots,
        group=group,
        prefix=prefix,
        vocab_size=int(model.config["vocab_size"]) if logprobs_topk > 0 else 0,
        logprobs_topk=int(logprobs_topk),
    )
