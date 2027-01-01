"""Standard PyTorch implementation of the BodyWash optimizer.

BodyWash resolves gradient conflicts between two momentum streams ``(M1, M2)``
in the eigenbasis of their symmetric Cross-Gram matrix:

    S = 0.5 * (M1^T M2 + M2^T M1) = V Lambda V^T

On cooperative modes (``lambda_i >= 0``, subspace ``V_+``), both streams are
combined. On conflicting modes (``lambda_i < 0``, subspace ``V_-``), BodyWash
filters the pre-polar direction, applies Muon polar orthogonalization, and
damps conflicting modes post-polar by ``w_i = kappa * (1 - c_i)`` where
``c_i = clip(-cos(M1 v_i, M2 v_i), 0, 1)``.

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
      - ``0.8`` (or any value in ``(0, 1]``): Smoothly interpolates between
        conservative MMSE damping (0.5) and full linear attenuation (1.0).
      - ``0.0``: Hard projection onto ``V_+`` (completely zeros out ``V_-``).
      - ``"adaptive"``: Matrix-level R^2-adaptive damping
        ``kappa_mat = 0.5 * (1 + c_mat^2)`` in ``[0.5, 1.0]`` where
        ``c_mat = max(-cos_F(M1, M2), 0)``.
conflict_mode : ``"keep_one"`` | ``"keep_both"`` | ``"drop_both"``, default ``"keep_one"``
    Pre-polar filtering rule on ``V_-``:
      - ``"keep_one"``: Keep primary stream ``M1`` on ``V_-`` (``M1 + M2 P_+``).
      - ``"drop_both"``: Drop both streams on ``V_-`` (``(M1 + M2) P_+``).
      - ``"keep_both"``: Keep both streams pre-polar (``M1 + M2``), relying on
        post-polar damping on ``V_-``.
solver : ``"eigh"`` | ``"qdwh"``, default ``"eigh"``
    Spectral solver for the Cross-Gram matrix:
      - ``"eigh"``: Exact symmetric eigendecomposition with per-mode damping.
      - ``"qdwh"``: Fast IEEE-fp32 Cholesky-Halley QDWH matrix sign with
        subspace-level post-polar damping (useful for very large matrices).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Literal, Mapping, Sequence

import torch
from torch.optim import Optimizer

KappaType = float | Literal["adaptive"]
ConflictMode = Literal["keep_one", "keep_both", "drop_both"]
SolverType = Literal["eigh", "qdwh"]
AspectScaling = Literal["muon", "rms", "none"]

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


def is_matrix_param_name(name: str, param: torch.Tensor) -> bool:
    """Return True if a named parameter should use the 2D BodyWash/Muon branch."""
    if param.ndim != 2:
        return False
    lower = name.lower()
    return not any(tok in lower for tok in _NON_MATRIX_NAME_TOKENS)


def is_row_matrix_param_name(name: str, param: torch.Tensor) -> bool:
    """Return True for row-indexed matrices (embeddings, lm_head, MoE routers)."""
    lower = name.lower()
    if any(tok in lower for tok in _NO_DECAY_NAME_TOKENS):
        return False
    return param.ndim >= 2 and any(tok in lower for tok in _ROW_MATRIX_NAME_TOKENS)


def is_no_decay_param_name(name: str, param: torch.Tensor) -> bool:
    """Return True for parameters excluded from decoupled weight decay."""
    lower = name.lower()
    return param.ndim < 2 or any(tok in lower for tok in _NO_DECAY_NAME_TOKENS)


@torch.no_grad()
def polar_newton_schulz(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Approximate the polar factor ``msign(G)`` via quintic Newton-Schulz."""
    dtype = compute_dtype if compute_dtype is not None else torch.float32
    X = G.to(dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    norm = torch.linalg.norm(X)
    if norm <= eps:
        out = torch.zeros_like(X, dtype=torch.float32)
        return out.T if transposed else out
    X = X / norm.clamp(min=eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    X = X.float()
    return X.T if transposed else X


@torch.no_grad()
def safe_eigh_sym(S: torch.Tensor, eps: float = 1e-30) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant, NaN-safe symmetric eigendecomposition for Cross-Gram matrices."""
    S_sym = 0.5 * (S.float() + S.float().T)
    s_rms = torch.sqrt(torch.mean(S_sym * S_sym))
    n = S_sym.shape[-1]
    if not torch.isfinite(s_rms) or s_rms <= eps:
        return (
            torch.zeros(n, device=S.device, dtype=torch.float32),
            torch.eye(n, device=S.device, dtype=torch.float32),
        )
    S_norm = 0.5 * (S_sym / s_rms + (S_sym / s_rms).T)
    eigvals_n, eigvecs_n = torch.linalg.eigh(S_norm)
    if not (torch.isfinite(eigvals_n).all() and torch.isfinite(eigvecs_n).all()):
        return (
            torch.zeros(n, device=S.device, dtype=torch.float32),
            torch.eye(n, device=S.device, dtype=torch.float32),
        )
    return eigvals_n * s_rms, eigvecs_n


@torch.no_grad()
def sign_qdwh(S: torch.Tensor, eps_floor: float = 1e-5, max_iter: int = 6) -> torch.Tensor:
    """IEEE-fp32 Cholesky-Halley QDWH matrix sign for symmetric Cross-Gram ``S``.

    Falls back automatically to exact ``safe_eigh_sym`` if any numerical
    instability is detected.
    """
    n = S.shape[-1]
    X = 0.5 * (S.float() + S.float().T)
    frob = torch.linalg.norm(X)
    if not torch.isfinite(frob) or frob <= 1e-30:
        return torch.eye(n, device=S.device, dtype=torch.float32)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # Power iteration upper bound on ||X||_2
        v = torch.linspace(-1.0, 1.0, n, device=X.device, dtype=torch.float32).unsqueeze(-1)
        v = v / v.norm().clamp(min=1e-12)
        for _ in range(8):
            v = X @ v
            vn = v.norm()
            if vn > 1e-12:
                v = v / vn
        smax = (X @ v).norm() * 1.10
        alpha = torch.minimum(torch.maximum(smax, frob * 1e-2), frob * 1.01).clamp(min=1e-12)
        X = X / alpha

        L = float(eps_floor)
        I = torch.eye(n, device=X.device, dtype=torch.float32)
        for _ in range(max_iter):
            L2 = L * L
            if L < 0.35:
                dd = (4.0 * (1.0 - L2) / (L2 * L2)) ** (1.0 / 3.0)
                sqd = math.sqrt(1.0 + dd)
                a = sqd + 0.5 * math.sqrt(8.0 - 4.0 * dd + 8.0 * (2.0 - L2) / (L2 * sqd))
                b = (a - 1.0) ** 2 / 4.0
                c = a + b - 1.0
                L = L * (a + b * L2) / (1.0 + c * L2)
                Z = I + c * (X @ X)
                Z = 0.5 * (Z + Z.T)
                chol, info = torch.linalg.cholesky_ex(Z)
                if int(info.item()) == 0:
                    rhs = torch.cholesky_solve(X, chol)
                else:
                    rhs, s_info = torch.linalg.solve_ex(Z + (1e-5 * max(1.0, c * 1e-7)) * I, X)
                    if int(s_info.item()) != 0 or not torch.isfinite(rhs).all():
                        lam, V = safe_eigh_sym(S)
                        sgn = torch.where(lam >= 0.0, 1.0, -1.0)
                        return (V * sgn.unsqueeze(0)) @ V.T
                X = (b / c) * X + (a - b / c) * rhs
                X = 0.5 * (X + X.T)
            else:
                X = 1.5 * X - 0.5 * (X @ (X @ X))
                X = 0.5 * (X + X.T)
                L = min(0.5 * L * (3.0 - L * L), 0.9999999)
            if 1.0 - L < 1e-5:
                X = 1.5 * X - 0.5 * (X @ (X @ X))
                X = 0.5 * (X + X.T)
                break

        if (not torch.isfinite(X).all()) or float(X.abs().max().item()) > 1.5:
            lam, V = safe_eigh_sym(S)
            sgn = torch.where(lam >= 0.0, 1.0, -1.0)
            X = (V * sgn.unsqueeze(0)) @ V.T
        return X
    finally:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def bodywash_matrix_update(
    m1: torch.Tensor,
    m2: torch.Tensor,
    *,
    kappa: KappaType = 0.5,
    conflict_mode: ConflictMode = "keep_one",
    post_polar_damping: bool = True,
    polar_steps: int = 5,
    solver: SolverType = "eigh",
    polar_dtype: torch.dtype | None = None,
    eps: float = 1e-30,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Compute one BodyWash matrix update from two momentum streams ``(m1, m2)``.

    Args:
        m1: Primary momentum matrix of shape ``(m, n)``.
        m2: Secondary (potentially conflicting) momentum matrix of shape ``(m, n)``.
        kappa: Post-polar damping scale on conflicting modes ``V_-``:
            - ``0.5`` (default): MMSE half-step damping ``0.5 * (1 - c_i)``.
            - ``1.0``: Pure linear cosine attenuation ``(1 - c_i)`` (no 0.5x factor;
              stronger step on partially conflicting modes).
            - ``0.8`` (or any float in ``[0, 1]``): Custom damping factor.
            - ``0.0``: Hard zeroing of ``V_-``.
            - ``"adaptive"``: Matrix-level ``0.5 * (1 + c_mat^2)`` in ``[0.5, 1.0]``.
        conflict_mode: Pre-polar filtering rule on ``V_-``:
            ``"keep_one"`` (``M1 + M2 P_+``), ``"drop_both"`` (``(M1 + M2) P_+``),
            or ``"keep_both"`` (``M1 + M2``).
        post_polar_damping: If False, skips post-polar shrinkage on ``V_-``.
        polar_steps: Number of quintic Newton-Schulz iterations for ``Polar``.
        solver: ``"eigh"`` (exact per-mode eigendecomposition) or ``"qdwh"``
            (fast Cholesky-Halley matrix sign + subspace damping).
        polar_dtype: Optional compute dtype inside Newton-Schulz (default fp32).
        eps: Numerical floor for norms.
        return_stats: If True, also return a dict of spectral conflict diagnostics.

    Returns:
        Orthogonalized and conflict-damped update matrix ``O`` with same shape as
        ``m1`` (float32), or ``(O, stats)`` when ``return_stats=True``.
    """
    _validate_kappa(kappa, "kappa")
    _validate_conflict_mode(conflict_mode)
    if solver not in ("eigh", "qdwh"):
        raise ValueError(f"solver must be 'eigh' or 'qdwh', got {solver!r}")
    if m1.ndim != 2 or m2.ndim != 2 or m1.shape != m2.shape:
        raise ValueError(f"m1 and m2 must be 2D matrices of identical shape, got {m1.shape} vs {m2.shape}")

    M1 = m1.float()
    M2 = m2.float()
    dot_mat = torch.sum(M1 * M2)
    n1_sq = torch.sum(M1 * M1)
    n2_sq = torch.sum(M2 * M2)
    cos_mat = dot_mat * torch.rsqrt(n1_sq.clamp(min=eps)) * torch.rsqrt(n2_sq.clamp(min=eps))

    # Orient tall (m >= n) so the symmetric Cross-Gram matrix S is n x n with n = min(m, n).
    transposed = M1.shape[0] < M1.shape[1]
    M1_t = M1.T if transposed else M1
    M2_t = M2.T if transposed else M2
    n_dim = M1_t.shape[1]

    if kappa == "adaptive":
        c_mat = (-cos_mat).clamp(0.0, 1.0)
        kappa_eff = 0.5 * (1.0 + c_mat * c_mat)
    else:
        kappa_eff = torch.tensor(float(kappa), device=M1.device, dtype=torch.float32)

    S = 0.5 * (M1_t.T @ M2_t + M2_t.T @ M1_t)

    if solver == "qdwh":
        # Unit-Frobenius pre-normalization keeps QDWH well-conditioned even at tiny grad norms.
        M1_u = M1_t * torch.rsqrt(n1_sq.clamp(min=eps))
        M2_u = M2_t * torch.rsqrt(n2_sq.clamp(min=eps))
        S_u = 0.5 * (M1_u.T @ M2_u + M2_u.T @ M1_u)
        I = torch.eye(n_dim, device=M1.device, dtype=torch.float32)
        S_sgn = sign_qdwh(S_u)
        Pp = 0.5 * (I + S_sgn)
        Pm = I - Pp

        if conflict_mode == "keep_one":
            M_dir = M1_t + M2_t @ Pp
        elif conflict_mode == "drop_both":
            M_dir = (M1_t + M2_t) @ Pp
        else:
            M_dir = M1_t + M2_t

        O_raw = polar_newton_schulz(M_dir, steps=polar_steps, compute_dtype=polar_dtype)
        if post_polar_damping:
            m1_neg = M1_t @ Pm
            m2_neg = M2_t @ Pm
            dot_neg = torch.sum(m1_neg * m2_neg)
            c_neg = (
                -dot_neg
                * torch.rsqrt(torch.sum(m1_neg * m1_neg).clamp(min=eps))
                * torch.rsqrt(torch.sum(m2_neg * m2_neg).clamp(min=eps))
            ).clamp(0.0, 1.0)
            w_neg = kappa_eff * (1.0 - c_neg)
            O_t = O_raw @ Pp + w_neg * (O_raw @ Pm)
        else:
            w_neg = torch.tensor(1.0, device=M1.device, dtype=torch.float32)
            O_t = O_raw

        O_t = torch.where(torch.isfinite(O_t), O_t, torch.zeros_like(O_t))
        O_out = O_t.T if transposed else O_t
        if not return_stats:
            return O_out
        pf = (torch.trace(Pp) / float(n_dim)).clamp(0.0, 1.0)
        S_neg = Pm @ S @ Pm
        nef = torch.sum(S_neg * S_neg) / torch.sum(S * S).clamp(min=eps)
        wp_mean = pf + (1.0 - pf) * w_neg
        return O_out, {
            "cos_mat": float(cos_mat.item()),
            "pos_eig_frac": float(pf.item()),
            "neg_energy_frac": float(nef.item()),
            "wp_mean": float(wp_mean.item()),
        }

    # Exact symmetric eigendecomposition path (default)
    eigvals, V = safe_eigh_sym(S, eps=eps)
    U1 = M1_t @ V
    U2 = M2_t @ V

    col_dot = torch.sum(U1 * U2, dim=0)
    col_n1_sq = torch.sum(U1 * U1, dim=0)
    col_n2_sq = torch.sum(U2 * U2, dim=0)
    cos_i = (
        col_dot
        * torch.rsqrt(col_n1_sq.clamp(min=eps))
        * torch.rsqrt(col_n2_sq.clamp(min=eps))
    )
    c_i = (-cos_i).clamp(0.0, 1.0)
    pos = col_dot >= 0.0

    # (b) Pre-polar filtering + Muon polar orthogonalization
    if conflict_mode == "keep_one":
        U_dir = U1 + U2 * pos.to(torch.float32).unsqueeze(0)
    elif conflict_mode == "drop_both":
        U_dir = (U1 + U2) * pos.to(torch.float32).unsqueeze(0)
    else:
        U_dir = U1 + U2
    M_dir = U_dir @ V.T
    O_raw = polar_newton_schulz(M_dir, steps=polar_steps, compute_dtype=polar_dtype)

    # (c) Post-polar damping on V_-
    if post_polar_damping:
        w = torch.where(pos, torch.ones_like(c_i), kappa_eff * (1.0 - c_i))
        O_t = ((O_raw @ V) * w.unsqueeze(0)) @ V.T
    else:
        w = torch.ones_like(c_i)
        O_t = O_raw

    O_t = torch.where(torch.isfinite(O_t), O_t, torch.zeros_like(O_t))
    O_out = O_t.T if transposed else O_t
    if not return_stats:
        return O_out
    neg_ev = torch.clamp(eigvals, max=0.0)
    stats = {
        "cos_mat": float(cos_mat.item()),
        "pos_eig_frac": float((eigvals > 0.0).float().mean().item()),
        "neg_energy_frac": float((torch.sum(neg_ev * neg_ev) / torch.sum(eigvals * eigvals).clamp(min=eps)).item()),
        "wp_mean": float(w.mean().item()),
    }
    return O_out, stats


@torch.no_grad()
def bodywash_vector_update(
    m1: torch.Tensor,
    m2: torch.Tensor,
    *,
    kappa: KappaType = 0.5,
    conflict_mode: ConflictMode = "keep_one",
    post_polar_damping: bool = True,
    is_row_matrix: bool = False,
    eps: float = 1e-30,
) -> torch.Tensor:
    """Exact ``n = 1`` BodyWash specialization along ``dim=-1`` for 1D and row-sparse tensors.

    Handles 1D RMSNorm/bias vectors, 2D embedding/lm_head matrices (per token row),
    and 3D stacked MoE routers.
    """
    _validate_kappa(kappa, "kappa")
    _validate_conflict_mode(conflict_mode)
    M1 = m1.float()
    M2 = m2.float()

    dot = torch.sum(M1 * M2, dim=-1, keepdim=True)
    n1_sq = torch.sum(M1 * M1, dim=-1, keepdim=True)
    n2_sq = torch.sum(M2 * M2, dim=-1, keepdim=True)
    cos = dot * torch.rsqrt(n1_sq.clamp(min=eps)) * torch.rsqrt(n2_sq.clamp(min=eps))
    c = (-cos).clamp(0.0, 1.0)
    pos = dot >= 0.0

    if kappa == "adaptive":
        if is_row_matrix and M1.ndim >= 2:
            dot_mat = torch.sum(dot, dim=-2, keepdim=True)
            n1_mat = torch.sum(n1_sq, dim=-2, keepdim=True)
            n2_mat = torch.sum(n2_sq, dim=-2, keepdim=True)
            cos_mat = dot_mat * torch.rsqrt(n1_mat.clamp(min=eps)) * torch.rsqrt(n2_mat.clamp(min=eps))
            c_mat = (-cos_mat).clamp(0.0, 1.0)
            kappa_eff = 0.5 * (1.0 + c_mat * c_mat)
        else:
            kappa_eff = torch.tensor(0.5, device=M1.device, dtype=torch.float32)
    else:
        kappa_eff = torch.tensor(float(kappa), device=M1.device, dtype=torch.float32)

    if conflict_mode == "keep_one":
        m_dir = M1 + M2 * pos.to(torch.float32)
    elif conflict_mode == "drop_both":
        m_dir = (M1 + M2) * pos.to(torch.float32)
    else:
        m_dir = M1 + M2

    if post_polar_damping:
        w = torch.where(pos, torch.ones_like(c), kappa_eff * (1.0 - c))
        return w * m_dir
    return m_dir


def _aspect_scale(shape: Sequence[int], mode: AspectScaling) -> float:
    if mode == "none":
        return 1.0
    d_out, d_in = int(shape[0]), int(shape[1])
    if mode == "muon":
        return math.sqrt(max(1.0, d_out / float(d_in)))
    if mode == "rms":
        return 0.2 * math.sqrt(float(max(d_out, d_in)))
    raise ValueError(f"aspect_scaling must be 'muon', 'rms', or 'none', got {mode!r}")


class BodyWash(Optimizer):
    """Standard PyTorch Optimizer implementing dual-stream BodyWash + AdamW.

    Usage (two-backward flow)::

        optimizer = BodyWash.from_named_parameters(
            model.named_parameters(),
            lr=3.5e-5,
            lr_1d=5e-6,
            kappa=0.5,          # default 0.5; set 1.0 for pure (1 - c_i) linear damping
        )
        optimizer.zero_grad()
        loss_primary.backward()
        optimizer.stash_primary_grads()
        loss_secondary.backward()
        optimizer.step()

    Usage (explicit gradient iterables)::

        optimizer.step(grads_primary=g1_list, grads_secondary=g2_list)

    Single-stream fallback: calling ``optimizer.step()`` without stashing or
    passing a secondary stream runs standard Muon + AdamW on ``p.grad``.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 3.5e-5,
        *,
        lr_1d: float | None = None,
        kappa: KappaType = 0.5,
        kappa_1d: KappaType | None = None,
        conflict_mode: ConflictMode = "keep_one",
        post_polar_damping: bool = True,
        beta: float = 0.9,
        betas_1d: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-4,
        eps: float = 1e-8,
        polar_steps: int = 5,
        solver: SolverType = "eigh",
        polar_dtype: torch.dtype | None = None,
        aspect_scaling: AspectScaling = "muon",
        use_bodywash: bool | None = None,
        is_row_matrix: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if lr_1d is not None and lr_1d < 0.0:
            raise ValueError(f"Invalid lr_1d: {lr_1d}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"Invalid beta: {beta}")
        if not (0.0 <= betas_1d[0] < 1.0 and 0.0 <= betas_1d[1] < 1.0):
            raise ValueError(f"Invalid betas_1d: {betas_1d}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        _validate_kappa(kappa, "kappa")
        if kappa_1d is not None:
            _validate_kappa(kappa_1d, "kappa_1d")
        _validate_conflict_mode(conflict_mode)
        if solver not in ("eigh", "qdwh"):
            raise ValueError(f"solver must be 'eigh' or 'qdwh', got {solver!r}")
        if aspect_scaling not in ("muon", "rms", "none"):
            raise ValueError(f"aspect_scaling must be 'muon', 'rms', or 'none', got {aspect_scaling!r}")

        defaults: dict[str, Any] = dict(
            lr=float(lr),
            lr_1d=float(lr if lr_1d is None else lr_1d),
            kappa=kappa,
            kappa_1d=kappa if kappa_1d is None else kappa_1d,
            conflict_mode=conflict_mode,
            post_polar_damping=bool(post_polar_damping),
            beta=float(beta),
            betas_1d=(float(betas_1d[0]), float(betas_1d[1])),
            weight_decay=float(weight_decay),
            eps=float(eps),
            polar_steps=int(polar_steps),
            solver=solver,
            polar_dtype=polar_dtype,
            aspect_scaling=aspect_scaling,
            use_bodywash=use_bodywash,
            is_row_matrix=bool(is_row_matrix),
        )
        super().__init__(params, defaults)
        self._stashed_primary: dict[int, torch.Tensor] = {}

    @classmethod
    def from_named_parameters(
        cls,
        named_parameters: Iterable[tuple[str, torch.Tensor]],
        lr: float = 3.5e-5,
        *,
        lr_1d: float | None = None,
        weight_decay: float = 1e-4,
        **kwargs: Any,
    ) -> BodyWash:
        """Partition a model's parameters into standard BodyWash groups automatically.

        Routes 2D hidden projection matrices to the BodyWash/Muon branch, row-indexed
        embeddings/lm_head/routers to the 1D/row AdamW branch (with weight decay),
        and norms/biases to the 1D AdamW branch (with zero weight decay).
        """
        matrix_params: list[torch.Tensor] = []
        row_decay_params: list[torch.Tensor] = []
        other_decay_params: list[torch.Tensor] = []
        no_decay_params: list[torch.Tensor] = []

        for name, param in named_parameters:
            if not param.requires_grad:
                continue
            if is_matrix_param_name(name, param):
                matrix_params.append(param)
            elif is_no_decay_param_name(name, param):
                no_decay_params.append(param)
            elif is_row_matrix_param_name(name, param):
                row_decay_params.append(param)
            else:
                other_decay_params.append(param)

        eff_lr_1d = lr if lr_1d is None else lr_1d
        groups: list[dict[str, Any]] = []
        if matrix_params:
            groups.append(
                {
                    "params": matrix_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "use_bodywash": True,
                    "is_row_matrix": False,
                }
            )
        if row_decay_params:
            groups.append(
                {
                    "params": row_decay_params,
                    "lr": eff_lr_1d,
                    "lr_1d": eff_lr_1d,
                    "weight_decay": weight_decay,
                    "use_bodywash": False,
                    "is_row_matrix": True,
                }
            )
        if other_decay_params:
            groups.append(
                {
                    "params": other_decay_params,
                    "lr": eff_lr_1d,
                    "lr_1d": eff_lr_1d,
                    "weight_decay": weight_decay,
                    "use_bodywash": False,
                    "is_row_matrix": False,
                }
            )
        if no_decay_params:
            groups.append(
                {
                    "params": no_decay_params,
                    "lr": eff_lr_1d,
                    "lr_1d": eff_lr_1d,
                    "weight_decay": 0.0,
                    "use_bodywash": False,
                    "is_row_matrix": False,
                }
            )
        return cls(groups, lr=lr, lr_1d=eff_lr_1d, weight_decay=weight_decay, **kwargs)

    @torch.no_grad()
    def stash_primary_grads(self, zero_grad: bool = True) -> None:
        """Stash current ``param.grad`` tensors as the primary stream ``G1``."""
        self._stashed_primary.clear()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._stashed_primary[id(p)] = p.grad.detach().clone()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def _resolve_grad_pair(
        self,
        p: torch.Tensor,
        g1_map: Mapping[int, torch.Tensor | None] | None,
        g2_map: Mapping[int, torch.Tensor | None] | None,
        has_dual: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if g1_map is not None:
            g1 = g1_map.get(id(p))
            g2 = g2_map.get(id(p)) if g2_map is not None else None
            return g1, g2
        if has_dual:
            return self._stashed_primary.get(id(p)), p.grad
        return p.grad, None

    @torch.no_grad()
    def step(  # type: ignore[override]
        self,
        closure: Any = None,
        *,
        grads_primary: Sequence[torch.Tensor | None] | Mapping[torch.Tensor, torch.Tensor | None] | None = None,
        grads_secondary: Sequence[torch.Tensor | None] | Mapping[torch.Tensor, torch.Tensor | None] | None = None,
        return_metrics: bool = False,
    ) -> Any:
        """Perform a single BodyWash optimization step.

        Args:
            closure: Optional closure that reevaluates the model and returns the loss.
            grads_primary: Optional explicit primary-stream gradients matching
                optimizer parameters (either a sequence in param order or a
                ``{param: grad}`` mapping).
            grads_secondary: Optional explicit secondary-stream gradients.
            return_metrics: If True, returns ``dict[str, float]`` diagnostics
                instead of the closure loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        all_params = [p for group in self.param_groups for p in group["params"]]
        g1_map: dict[int, torch.Tensor | None] | None = None
        g2_map: dict[int, torch.Tensor | None] | None = None
        if grads_primary is not None:
            if isinstance(grads_primary, Mapping):
                g1_map = {id(k): v for k, v in grads_primary.items()}
            else:
                if len(grads_primary) != len(all_params):
                    raise ValueError(f"grads_primary length {len(grads_primary)} != {len(all_params)} params")
                g1_map = {id(p): g for p, g in zip(all_params, grads_primary)}
        if grads_secondary is not None:
            if isinstance(grads_secondary, Mapping):
                g2_map = {id(k): v for k, v in grads_secondary.items()}
            else:
                if len(grads_secondary) != len(all_params):
                    raise ValueError(f"grads_secondary length {len(grads_secondary)} != {len(all_params)} params")
                g2_map = {id(p): g for p, g in zip(all_params, grads_secondary)}

        has_dual = bool(self._stashed_primary) or (grads_secondary is not None)

        cos_sum = 0.0
        pos_eig_sum = 0.0
        neg_energy_sum = 0.0
        wp_sum = 0.0
        mat_count = 0
        upd_sq_sum = 0.0

        for group in self.param_groups:
            lr = float(group["lr"])
            lr_1d = float(group["lr_1d"])
            kappa = group["kappa"]
            kappa_1d = group["kappa_1d"]
            conflict_mode = group["conflict_mode"]
            post_polar_damping = bool(group["post_polar_damping"])
            beta = float(group["beta"])
            b1, b2 = group["betas_1d"]
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            polar_steps = int(group["polar_steps"])
            solver = group["solver"]
            polar_dtype = group["polar_dtype"]
            aspect_mode = group["aspect_scaling"]
            group_bw = group["use_bodywash"]
            is_row_mat = bool(group["is_row_matrix"])

            for p in group["params"]:
                g1_raw, g2_raw = self._resolve_grad_pair(p, g1_map, g2_map, has_dual)
                if g1_raw is None and g2_raw is None:
                    continue

                g1 = torch.zeros_like(p, dtype=torch.float32) if g1_raw is None else g1_raw.detach().float()
                g2 = (
                    None
                    if not has_dual
                    else (torch.zeros_like(p, dtype=torch.float32) if g2_raw is None else g2_raw.detach().float())
                )

                state = self.state[p]
                use_mat = (p.ndim == 2) if group_bw is None else (bool(group_bw) and p.ndim == 2)

                if use_mat:
                    if len(state) == 0:
                        state["step"] = 0
                        state["m1"] = torch.zeros_like(p, dtype=torch.float32)
                        if has_dual:
                            state["m2"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    m1 = state["m1"].mul_(beta).add_(g1, alpha=1.0 - beta)
                    scale = _aspect_scale(p.shape, aspect_mode)

                    if g2 is not None:
                        if "m2" not in state:
                            state["m2"] = torch.zeros_like(p, dtype=torch.float32)
                        m2 = state["m2"].mul_(beta).add_(g2, alpha=1.0 - beta)
                        if return_metrics:
                            O, st = bodywash_matrix_update(
                                m1,
                                m2,
                                kappa=kappa,
                                conflict_mode=conflict_mode,
                                post_polar_damping=post_polar_damping,
                                polar_steps=polar_steps,
                                solver=solver,
                                polar_dtype=polar_dtype,
                                return_stats=True,
                            )
                            cos_sum += st["cos_mat"]
                            pos_eig_sum += st["pos_eig_frac"]
                            neg_energy_sum += st["neg_energy_frac"]
                            wp_sum += st["wp_mean"]
                            mat_count += 1
                        else:
                            O = bodywash_matrix_update(
                                m1,
                                m2,
                                kappa=kappa,
                                conflict_mode=conflict_mode,
                                post_polar_damping=post_polar_damping,
                                polar_steps=polar_steps,
                                solver=solver,
                                polar_dtype=polar_dtype,
                                return_stats=False,
                            )
                    else:
                        O = polar_newton_schulz(m1, steps=polar_steps, compute_dtype=polar_dtype)

                    delta = (-lr * scale) * O
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(delta.to(p.dtype))
                    if return_metrics:
                        upd_sq_sum += float(torch.sum(delta * delta).item())
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["m1"] = torch.zeros_like(p, dtype=torch.float32)
                        state["v"] = torch.zeros_like(p, dtype=torch.float32)
                        if has_dual:
                            state["m2"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    step_t = state["step"]
                    m1 = state["m1"].mul_(b1).add_(g1, alpha=1.0 - b1)

                    if g2 is not None:
                        if "m2" not in state:
                            state["m2"] = torch.zeros_like(p, dtype=torch.float32)
                        m2 = state["m2"].mul_(b1).add_(g2, alpha=1.0 - b1)
                        m_eff = bodywash_vector_update(
                            m1,
                            m2,
                            kappa=kappa_1d,
                            conflict_mode=conflict_mode,
                            post_polar_damping=post_polar_damping,
                            is_row_matrix=is_row_mat,
                        )
                        # Uncancelled second moment: g1^2 + g2^2 avoids denominator collapse when g1 ~= -g2.
                        v_src = g1 * g1 + g2 * g2
                    else:
                        m_eff = m1
                        v_src = g1 * g1

                    v = state["v"].mul_(b2).add_(v_src, alpha=1.0 - b2)
                    bc1 = max(1.0 - b1**step_t, 1e-6)
                    bc2 = max(1.0 - b2**step_t, 1e-6)
                    m_hat = m_eff / bc1
                    v_hat = v / bc2

                    step_lr = lr_1d if group_bw is None else lr
                    delta = -step_lr * m_hat / (torch.sqrt(v_hat.clamp(min=0.0)) + eps)
                    if wd > 0.0:
                        p.mul_(1.0 - step_lr * wd)
                    p.add_(delta.to(p.dtype))
                    if return_metrics:
                        upd_sq_sum += float(torch.sum(delta * delta).item())

        self._stashed_primary.clear()
        if return_metrics:
            denom = float(max(mat_count, 1))
            return {
                "update_norm": math.sqrt(upd_sq_sum),
                "cos_mean": cos_sum / denom,
                "pos_eig_frac": pos_eig_sum / denom,
                "neg_energy_frac": neg_energy_sum / denom,
                "wp_mean": wp_sum / denom,
            }
        return loss
