"""Standard JAX / Optax implementation of the BodyWash optimizer.

Provides:
  1. Pure functional primitives (``newton_schulz_polar``, ``safe_eigh_sym``,
     ``bodywash_matrix_update``, ``bodywash_vector_update``) that are 100%
     compatible with ``jax.jit``, ``jax.vmap``, and ``jax.shard_map``.
  2. Standard Optax ``GradientTransformation`` factory ``bodywash(...)``:

         tx = bodywash(
             lr=3.5e-5,
             lr_1d=5e-6,
             kappa=0.5,          # default 0.5; set 1.0 for pure (1 - c_i) damping
         )
         state = tx.init(params)
         updates, state = tx.update((grads_primary, grads_secondary), state, params)
         params = optax.apply_updates(params, updates)

Key tunable hyperparameters
---------------------------
kappa : float or ``"adaptive"``, default ``0.5``
    Post-polar conflict damping factor on ``V_-``:
      - ``0.5`` (default): MMSE half-step damping ``w_i = 0.5 * (1 - c_i)``.
        Recommended default for high-variance streams (e.g., async/quantized RL).
      - ``1.0``: Pure linear cosine attenuation ``w_i = 1 - c_i`` without the
        extra 0.5x half-step shrink. Preserves stronger updates on mildly
        conflicting modes; often preferable when the primary stream has clean
        supervised signal or low variance.
      - ``0.8`` (or any float in ``[0, 1]``): Smoothly interpolates between
        conservative MMSE damping (0.5) and full linear attenuation (1.0).
      - ``0.0``: Hard projection onto ``V_+`` (zeros out ``V_-`` completely).
      - ``"adaptive"``: Matrix-level R^2-adaptive damping
        ``kappa_mat = 0.5 * (1 + c_mat^2)`` in ``[0.5, 1.0]`` where
        ``c_mat = max(-cos_F(M1, M2), 0)``.
conflict_mode : ``"keep_one"`` | ``"keep_both"`` | ``"drop_both"``, default ``"keep_one"``
    Pre-polar filtering rule on ``V_-``:
      - ``"keep_one"``: Keep primary stream ``M1`` on ``V_-`` (``M1 + M2 P_+``).
      - ``"drop_both"``: Drop both streams on ``V_-`` (``(M1 + M2) P_+``).
      - ``"keep_both"``: Keep both streams pre-polar (``M1 + M2``).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

KappaType = float | Literal["adaptive"]
ConflictMode = Literal["keep_one", "keep_both", "drop_both"]
AspectScaling = Literal["muon", "rms", "none"]
ScalarOrSchedule = float | Callable[[jax.Array], jax.Array]

_NON_MATRIX_NAME_TOKENS = ("embed", "lm_head", "head", "norm", "bias", "router", "mlp.gate")
_NO_DECAY_NAME_TOKENS = ("norm", "bias")
_ROW_MATRIX_NAME_TOKENS = ("embed", "lm_head", "mlp.gate", "router")


def _validate_kappa(kappa: KappaType, name: str = "kappa") -> None:
    if isinstance(kappa, str):
        if kappa != "adaptive":
            raise ValueError(f"{name} string mode must be 'adaptive', got {kappa!r}")
        return
    val = float(kappa)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0] or 'adaptive', got {kappa!r}")


def _validate_conflict_mode(mode: str) -> None:
    if mode not in ("keep_one", "keep_both", "drop_both"):
        raise ValueError(f"conflict_mode must be 'keep_one', 'keep_both', or 'drop_both', got {mode!r}")


def _path_to_str(path: tuple[Any, ...]) -> str:
    parts = []
    for elem in path:
        if hasattr(elem, "key"):
            parts.append(str(elem.key))
        elif hasattr(elem, "name"):
            parts.append(str(elem.name))
        elif hasattr(elem, "idx"):
            parts.append(str(elem.idx))
        else:
            parts.append(str(elem))
    return ".".join(parts)


def is_matrix_param(path_str: str, arr: jax.Array) -> bool:
    """Return True if a leaf parameter should use the 2D BodyWash/Muon branch."""
    if arr.ndim != 2:
        return False
    lower = path_str.lower()
    return not any(tok in lower for tok in _NON_MATRIX_NAME_TOKENS)


def is_row_matrix_param(path_str: str, arr: jax.Array) -> bool:
    """Return True for row-indexed matrices (embeddings, lm_head, MoE routers)."""
    lower = path_str.lower()
    if any(tok in lower for tok in _NO_DECAY_NAME_TOKENS):
        return False
    return arr.ndim >= 2 and any(tok in lower for tok in _ROW_MATRIX_NAME_TOKENS)


def is_no_decay_param(path_str: str, arr: jax.Array) -> bool:
    """Return True for parameters excluded from decoupled weight decay."""
    lower = path_str.lower()
    return arr.ndim < 2 or any(tok in lower for tok in _NO_DECAY_NAME_TOKENS)


def newton_schulz_polar(G: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
    """Approximate the polar factor ``msign(G)`` via quintic Newton-Schulz in float32."""
    X = G.astype(jnp.float32)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    norm = jnp.linalg.norm(X)
    X = jnp.where(norm > eps, X / jnp.maximum(norm, eps), jnp.zeros_like(X))
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


def safe_eigh_sym(S: jax.Array, eps: float = 1e-30) -> tuple[jax.Array, jax.Array]:
    """Scale-invariant, NaN-safe symmetric eigendecomposition for Cross-Gram matrices."""
    S_sym = jnp.float32(0.5) * (S.astype(jnp.float32) + S.astype(jnp.float32).T)
    s_rms = jnp.sqrt(jnp.mean(S_sym * S_sym))
    nonzero = s_rms > jnp.float32(eps)
    S_norm = jnp.where(nonzero, S_sym / jnp.maximum(s_rms, jnp.float32(eps)), jnp.zeros_like(S_sym))
    S_norm = jnp.float32(0.5) * (S_norm + S_norm.T)
    ev_n, evec_n = jnp.linalg.eigh(S_norm)
    ok = nonzero & jnp.all(jnp.isfinite(ev_n)) & jnp.all(jnp.isfinite(evec_n))
    n = S_sym.shape[-1]
    ev = jnp.where(ok, ev_n * s_rms, jnp.zeros((n,), dtype=jnp.float32))
    evec = jnp.where(ok, evec_n, jnp.eye(n, dtype=jnp.float32))
    return ev, evec


def compute_kappa_matrix(cos_mat: jax.Array, kappa: KappaType) -> jax.Array:
    """Resolve scalar or matrix-level R^2-adaptive damping factor kappa."""
    if kappa == "adaptive":
        c_mat = jnp.clip(-cos_mat, jnp.float32(0.0), jnp.float32(1.0))
        return jnp.float32(0.5) * (jnp.float32(1.0) + c_mat * c_mat)
    return jnp.float32(float(kappa))


def bodywash_matrix_update_from_eigh(
    m1_t: jax.Array,
    m2_t: jax.Array,
    eigvals: jax.Array,
    eigvecs: jax.Array,
    cos_mat: jax.Array,
    *,
    kappa: KappaType = 0.5,
    conflict_mode: ConflictMode = "keep_one",
    post_polar_damping: bool = True,
    polar_steps: int = 5,
    eps: float = 1e-30,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Post-eigh stage of BodyWash on a tall-oriented ``(m >= n)`` matrix pair.

    Exposed as a separate primitive so batched-eigh MoE kernels can fuse
    ``eigh`` across hundreds of expert matrices while reusing the exact same
    BodyWash math.
    """
    _validate_kappa(kappa, "kappa")
    _validate_conflict_mode(conflict_mode)

    U1 = m1_t @ eigvecs
    U2 = m2_t @ eigvecs
    col_dot = jnp.sum(U1 * U2, axis=0)
    col_n1_sq = jnp.sum(U1 * U1, axis=0)
    col_n2_sq = jnp.sum(U2 * U2, axis=0)
    cos_i = (
        col_dot
        * jax.lax.rsqrt(jnp.maximum(col_n1_sq, jnp.float32(eps)))
        * jax.lax.rsqrt(jnp.maximum(col_n2_sq, jnp.float32(eps)))
    )
    c_i = jnp.clip(-cos_i, jnp.float32(0.0), jnp.float32(1.0))
    pos = col_dot >= jnp.float32(0.0)
    pos_f = pos.astype(jnp.float32)

    # (b) Pre-polar filtering + Muon polar orthogonalization
    if conflict_mode == "keep_one":
        U_dir = U1 + U2 * pos_f[None, :]
    elif conflict_mode == "drop_both":
        U_dir = (U1 + U2) * pos_f[None, :]
    else:
        U_dir = U1 + U2

    M_dir = U_dir @ eigvecs.T
    m_dir_norm = jnp.sqrt(jnp.sum(M_dir * M_dir))
    O_raw = jnp.where(
        m_dir_norm > jnp.float32(eps),
        newton_schulz_polar(M_dir, steps=polar_steps),
        jnp.zeros_like(M_dir),
    )

    # (c) Post-polar damping on V_-
    if post_polar_damping:
        kappa_eff = compute_kappa_matrix(cos_mat, kappa)
        w = jnp.where(pos, jnp.float32(1.0), kappa_eff * (jnp.float32(1.0) - c_i))
        O_t = ((O_raw @ eigvecs) * w[None, :]) @ eigvecs.T
    else:
        w = jnp.ones_like(c_i)
        O_t = O_raw

    O_t = jnp.where(jnp.isfinite(O_t), O_t, jnp.zeros_like(O_t))
    neg_ev = jnp.minimum(eigvals, jnp.float32(0.0))
    stats = {
        "cos_mat": cos_mat,
        "pos_eig_frac": jnp.mean((eigvals > jnp.float32(0.0)).astype(jnp.float32)),
        "neg_energy_frac": jnp.sum(neg_ev * neg_ev) / jnp.maximum(jnp.sum(eigvals * eigvals), jnp.float32(eps)),
        "wp_mean": jnp.mean(w),
    }
    return O_t, stats


def bodywash_matrix_update(
    m1: jax.Array,
    m2: jax.Array,
    *,
    kappa: KappaType = 0.5,
    conflict_mode: ConflictMode = "keep_one",
    post_polar_damping: bool = True,
    polar_steps: int = 5,
    eps: float = 1e-30,
    return_stats: bool = False,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Compute one BodyWash matrix update from two momentum streams ``(m1, m2)``.

    Args:
        m1: Primary momentum matrix of shape ``(m, n)``.
        m2: Secondary momentum matrix of shape ``(m, n)``.
        kappa: Post-polar damping factor on ``V_-``:
            - ``0.5`` (default): MMSE half-step damping ``0.5 * (1 - c_i)``.
            - ``1.0``: Pure linear cosine attenuation ``(1 - c_i)``.
            - ``0.8`` (or any float in ``[0, 1]``): Custom damping factor.
            - ``0.0``: Hard zeroing of ``V_-``.
            - ``"adaptive"``: Matrix-level ``0.5 * (1 + c_mat^2)`` in ``[0.5, 1.0]``.
        conflict_mode: Pre-polar rule on ``V_-`` (``"keep_one"``, ``"keep_both"``, ``"drop_both"``).
        post_polar_damping: Whether to apply post-polar damping on ``V_-``.
        polar_steps: Quintic Newton-Schulz iterations for ``Polar``.
        eps: Numerical norm floor.
        return_stats: If True, also return spectral conflict diagnostics.
    """
    _validate_kappa(kappa, "kappa")
    _validate_conflict_mode(conflict_mode)

    M1 = m1.astype(jnp.float32)
    M2 = m2.astype(jnp.float32)
    dot_mat = jnp.sum(M1 * M2)
    cos_mat = (
        dot_mat
        * jax.lax.rsqrt(jnp.maximum(jnp.sum(M1 * M1), jnp.float32(eps)))
        * jax.lax.rsqrt(jnp.maximum(jnp.sum(M2 * M2), jnp.float32(eps)))
    )
    transposed = M1.shape[0] < M1.shape[1]
    M1_t = M1.T if transposed else M1
    M2_t = M2.T if transposed else M2

    # (a) Symmetric Cross-Gram eigenbasis (V_+, V_-)
    Gc = M1_t.T @ M2_t
    S = jnp.float32(0.5) * (Gc + Gc.T)
    eigvals, eigvecs = safe_eigh_sym(S, eps=eps)

    O_t, stats = bodywash_matrix_update_from_eigh(
        M1_t,
        M2_t,
        eigvals,
        eigvecs,
        cos_mat,
        kappa=kappa,
        conflict_mode=conflict_mode,
        post_polar_damping=post_polar_damping,
        polar_steps=polar_steps,
        eps=eps,
    )
    O_out = O_t.T if transposed else O_t
    return (O_out, stats) if return_stats else O_out


def bodywash_vector_update(
    m1: jax.Array,
    m2: jax.Array,
    *,
    kappa: KappaType = 0.5,
    conflict_mode: ConflictMode = "keep_one",
    post_polar_damping: bool = True,
    is_row_matrix: bool = False,
    eps: float = 1e-30,
) -> jax.Array:
    """Exact ``n = 1`` BodyWash specialization along ``axis=-1`` for 1D and row-sparse tensors."""
    _validate_kappa(kappa, "kappa")
    _validate_conflict_mode(conflict_mode)

    M1 = m1.astype(jnp.float32)
    M2 = m2.astype(jnp.float32)
    dot = jnp.sum(M1 * M2, axis=-1, keepdims=True)
    n1_sq = jnp.sum(M1 * M1, axis=-1, keepdims=True)
    n2_sq = jnp.sum(M2 * M2, axis=-1, keepdims=True)
    cos = (
        dot
        * jax.lax.rsqrt(jnp.maximum(n1_sq, jnp.float32(eps)))
        * jax.lax.rsqrt(jnp.maximum(n2_sq, jnp.float32(eps)))
    )
    c = jnp.clip(-cos, jnp.float32(0.0), jnp.float32(1.0))
    pos = dot >= jnp.float32(0.0)
    pos_f = pos.astype(jnp.float32)

    if kappa == "adaptive":
        if is_row_matrix and M1.ndim >= 2:
            dot_mat = jnp.sum(dot, axis=-2, keepdims=True)
            n1_mat = jnp.sum(n1_sq, axis=-2, keepdims=True)
            n2_mat = jnp.sum(n2_sq, axis=-2, keepdims=True)
            cos_mat = (
                dot_mat
                * jax.lax.rsqrt(jnp.maximum(n1_mat, jnp.float32(eps)))
                * jax.lax.rsqrt(jnp.maximum(n2_mat, jnp.float32(eps)))
            )
            c_mat = jnp.clip(-cos_mat, jnp.float32(0.0), jnp.float32(1.0))
            kappa_eff = jnp.float32(0.5) * (jnp.float32(1.0) + c_mat * c_mat)
        else:
            kappa_eff = jnp.float32(0.5)
    else:
        kappa_eff = jnp.float32(float(kappa))

    if conflict_mode == "keep_one":
        m_dir = M1 + M2 * pos_f
    elif conflict_mode == "drop_both":
        m_dir = (M1 + M2) * pos_f
    else:
        m_dir = M1 + M2

    if post_polar_damping:
        w = jnp.where(pos, jnp.float32(1.0), kappa_eff * (jnp.float32(1.0) - c))
        return w * m_dir
    return m_dir


def _aspect_scale(shape: tuple[int, ...], mode: AspectScaling) -> float:
    if mode == "none":
        return 1.0
    d_out, d_in = int(shape[0]), int(shape[1])
    if mode == "muon":
        return math.sqrt(max(1.0, d_out / float(d_in)))
    if mode == "rms":
        return 0.2 * math.sqrt(float(max(d_out, d_in)))
    raise ValueError(f"aspect_scaling must be 'muon', 'rms', or 'none', got {mode!r}")


class BodyWashState(NamedTuple):
    """Optax state for dual-stream BodyWash + AdamW."""

    step: jax.Array
    m1: Any
    m2: Any
    v: Any


def _eval_lr(lr: ScalarOrSchedule, step: jax.Array) -> jax.Array:
    if callable(lr):
        return jnp.asarray(lr(step), dtype=jnp.float32)
    return jnp.asarray(lr, dtype=jnp.float32)


def _resolve_mask(mask: Any, params: Any, default_fn: Callable[[str, jax.Array], bool]) -> Any:
    if mask is None:
        leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(params)
        flags = [default_fn(_path_to_str(p), arr) for p, arr in leaves_with_path]
        return jax.tree_util.tree_unflatten(treedef, flags)
    if callable(mask):
        return jax.tree.map(mask, params)
    return mask


def bodywash(
    lr: ScalarOrSchedule = 3.5e-5,
    *,
    lr_1d: ScalarOrSchedule | None = None,
    kappa: KappaType = 0.5,
    kappa_1d: KappaType | None = None,
    conflict_mode: ConflictMode = "keep_one",
    post_polar_damping: bool = True,
    beta: float = 0.9,
    betas_1d: tuple[float, float] = (0.9, 0.999),
    weight_decay: float = 1e-4,
    eps: float = 1e-8,
    polar_steps: int = 5,
    aspect_scaling: AspectScaling = "muon",
    matrix_mask: Any = None,
    no_decay_mask: Any = None,
    momentum_dtype: Any = jnp.float32,
) -> optax.GradientTransformation:
    """Create a standard Optax ``GradientTransformation`` for BodyWash.

    Pass a tuple ``(grads_primary, grads_secondary)`` to ``tx.update(...)`` for
    dual-stream BodyWash updates. Passing a single gradient PyTree falls back
    cleanly to standard Muon (2D matrices) + AdamW (1D / embeddings / heads).
    """
    _validate_kappa(kappa, "kappa")
    eff_kappa_1d: KappaType = kappa if kappa_1d is None else kappa_1d
    _validate_kappa(eff_kappa_1d, "kappa_1d")
    _validate_conflict_mode(conflict_mode)
    if aspect_scaling not in ("muon", "rms", "none"):
        raise ValueError(f"aspect_scaling must be 'muon', 'rms', or 'none', got {aspect_scaling!r}")

    eff_lr_1d = lr if lr_1d is None else lr_1d
    b_mat = float(beta)
    b1, b2 = float(betas_1d[0]), float(betas_1d[1])
    wd = float(weight_decay)

    def init_fn(params: Any) -> BodyWashState:
        mat_flags = _resolve_mask(matrix_mask, params, is_matrix_param)
        m1 = jax.tree.map(
            lambda p, is_m: jnp.zeros_like(p, dtype=momentum_dtype if is_m else jnp.float32),
            params,
            mat_flags,
        )
        m2 = jax.tree.map(
            lambda p, is_m: jnp.zeros_like(p, dtype=momentum_dtype if is_m else jnp.float32),
            params,
            mat_flags,
        )
        v = jax.tree.map(
            lambda p, is_m: jnp.zeros((), dtype=jnp.float32) if is_m else jnp.zeros_like(p, dtype=jnp.float32),
            params,
            mat_flags,
        )
        return BodyWashState(step=jnp.array(0, dtype=jnp.int32), m1=m1, m2=m2, v=v)

    def update_fn(
        grads: Any,
        state: BodyWashState,
        params: Any = None,
    ) -> tuple[Any, BodyWashState]:
        if params is None:
            raise ValueError("BodyWash Optax update requires `params` (for decoupled weight decay and shapes).")

        # Detect dual-stream tuple (grads_primary, grads_secondary) vs single-stream PyTree.
        is_dual = (
            isinstance(grads, tuple)
            and len(grads) == 2
            and jax.tree_util.tree_structure(grads[0]) == jax.tree_util.tree_structure(params)
            and jax.tree_util.tree_structure(grads[1]) == jax.tree_util.tree_structure(params)
        )
        g1_tree, g2_tree = grads if is_dual else (grads, None)

        step = state.step + jnp.int32(1)
        lr_mat_t = _eval_lr(lr, state.step)
        lr_1d_t = _eval_lr(eff_lr_1d, state.step)
        inv_bc1 = jnp.float32(1.0) / jnp.maximum(
            jnp.float32(1.0) - jnp.float32(b1) ** step.astype(jnp.float32), jnp.float32(1e-6)
        )
        inv_bc2 = jnp.float32(1.0) / jnp.maximum(
            jnp.float32(1.0) - jnp.float32(b2) ** step.astype(jnp.float32), jnp.float32(1e-6)
        )

        mat_flags = _resolve_mask(matrix_mask, params, is_matrix_param)
        no_decay_flags = _resolve_mask(no_decay_mask, params, is_no_decay_param)
        row_flags = _resolve_mask(None, params, is_row_matrix_param)

        leaves_p, treedef = jax.tree_util.tree_flatten(params)
        leaves_g1 = jax.tree_util.tree_leaves(g1_tree)
        leaves_g2 = jax.tree_util.tree_leaves(g2_tree) if is_dual else [None] * len(leaves_p)
        leaves_m1 = jax.tree_util.tree_leaves(state.m1)
        leaves_m2 = jax.tree_util.tree_leaves(state.m2)
        leaves_v = jax.tree_util.tree_leaves(state.v)
        leaves_is_m = jax.tree_util.tree_leaves(mat_flags)
        leaves_no_wd = jax.tree_util.tree_leaves(no_decay_flags)
        leaves_is_row = jax.tree_util.tree_leaves(row_flags)

        out_updates = []
        out_m1 = []
        out_m2 = []
        out_v = []

        for p, g1, g2, m1_prev, m2_prev, v_prev, is_m, no_wd, is_row in zip(
            leaves_p,
            leaves_g1,
            leaves_g2,
            leaves_m1,
            leaves_m2,
            leaves_v,
            leaves_is_m,
            leaves_no_wd,
            leaves_is_row,
        ):
            g1_f = g1.astype(jnp.float32)
            p_f = p.astype(jnp.float32)
            wd_eff = jnp.float32(0.0 if no_wd else wd)

            if is_m and p.ndim == 2:
                m1_new = jnp.float32(b_mat) * m1_prev.astype(jnp.float32) + jnp.float32(1.0 - b_mat) * g1_f
                scale = jnp.float32(_aspect_scale(p.shape, aspect_scaling))
                if g2 is not None:
                    g2_f = g2.astype(jnp.float32)
                    m2_new = jnp.float32(b_mat) * m2_prev.astype(jnp.float32) + jnp.float32(1.0 - b_mat) * g2_f
                    O = bodywash_matrix_update(
                        m1_new,
                        m2_new,
                        kappa=kappa,
                        conflict_mode=conflict_mode,
                        post_polar_damping=post_polar_damping,
                        polar_steps=polar_steps,
                    )
                    m2_store = m2_new.astype(m2_prev.dtype)
                else:
                    O = newton_schulz_polar(m1_new, steps=polar_steps)
                    m2_store = m2_prev

                upd = (-lr_mat_t * scale) * O - (lr_mat_t * wd_eff) * p_f
                out_updates.append(upd.astype(p.dtype))
                out_m1.append(m1_new.astype(m1_prev.dtype))
                out_m2.append(m2_store)
                out_v.append(v_prev)
            else:
                m1_new = jnp.float32(b1) * m1_prev.astype(jnp.float32) + jnp.float32(1.0 - b1) * g1_f
                if g2 is not None:
                    g2_f = g2.astype(jnp.float32)
                    m2_new = jnp.float32(b1) * m2_prev.astype(jnp.float32) + jnp.float32(1.0 - b1) * g2_f
                    m_eff = bodywash_vector_update(
                        m1_new,
                        m2_new,
                        kappa=eff_kappa_1d,
                        conflict_mode=conflict_mode,
                        post_polar_damping=post_polar_damping,
                        is_row_matrix=bool(is_row),
                    )
                    v_src = g1_f * g1_f + g2_f * g2_f
                    m2_store = m2_new
                else:
                    m_eff = m1_new
                    v_src = g1_f * g1_f
                    m2_store = m2_prev

                v_new = jnp.float32(b2) * v_prev.astype(jnp.float32) + jnp.float32(1.0 - b2) * v_src
                m_hat = m_eff * inv_bc1
                v_hat = v_new * inv_bc2
                upd = -lr_1d_t * m_hat / (jnp.sqrt(jnp.maximum(v_hat, jnp.float32(0.0))) + jnp.float32(eps))
                upd = upd - (lr_1d_t * wd_eff) * p_f
                out_updates.append(upd.astype(p.dtype))
                out_m1.append(m1_new)
                out_m2.append(m2_store)
                out_v.append(v_new)

        new_state = BodyWashState(
            step=step,
            m1=jax.tree_util.tree_unflatten(treedef, out_m1),
            m2=jax.tree_util.tree_unflatten(treedef, out_m2),
            v=jax.tree_util.tree_unflatten(treedef, out_v),
        )
        return jax.tree_util.tree_unflatten(treedef, out_updates), new_state

    return optax.GradientTransformation(init_fn, update_fn)
