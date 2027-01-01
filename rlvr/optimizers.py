"""RLVR sharded optimizers wrapping ``bodywash.jax_optim`` and core baselines.

Supports dense stacked transformer weights ``[L, d_out, d_in]`` (e.g., Qwen3-0.6B)
and 4D expert-parallel MoE tensors ``[L, E, d_in, d_out]`` (e.g., Qwen3-30B-A3B)
with zero cross-device all-gathers inside matrix spectral / polar steps.

Supported optimizers:
  - ``bodywash``   : Dual-stream BodyWash (Cross-Gram spectral filter + Muon polar
                     + post-polar damping ``w = kappa * (1 - c_i)`` on ``V_-``)
                     for 2D/MoE matrices, and exact ``n = 1`` BodyWash + uncancelled
                     second-moment AdamW for 1D norms, embeddings, heads, and routers.
  - ``muon``       : Single-stream hybrid Muon + AdamW baseline (also used for SC+Muon).
  - ``sym_pcgrad`` : Dual-stream symmetric per-matrix PCGrad + Muon/AdamW baseline.
  - ``pcgrad``     : Dual-stream asymmetric per-matrix PCGrad + Muon/AdamW baseline.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P, reshard

from bodywash.jax_optim import (
    ConflictMode,
    KappaType,
    bodywash_matrix_update,
    bodywash_matrix_update_from_eigh,
    bodywash_vector_update,
    newton_schulz_polar,
    safe_eigh_sym,
)

_MUON_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def is_muon_key(key: str, arr=None) -> bool:
    """2D/MoE transformer projection weights use Muon/BodyWash; norms, embeddings, heads, routers use AdamW."""
    if not key.endswith(".weight"):
        return False
    if any(tok in key for tok in ("norm", "embed_tokens", "lm_head", "mlp.gate.weight")):
        return False
    if key.startswith("model.layers.") and any(proj in key for proj in _MUON_PROJS):
        return True
    if arr is not None and arr.ndim == 2 and not any(tok in key for tok in ("embed", "head", "norm")):
        return True
    return False


def is_expert_key(key: str, arr) -> bool:
    return ("experts" in key) and (arr.ndim == 4)


def is_vocab_or_router_key(key: str, arr) -> bool:
    kl = key.lower()
    if "norm" in kl or "bias" in kl:
        return False
    return (arr.ndim >= 2) and ("embed" in kl or "lm_head" in kl or "mlp.gate" in kl or "router" in kl)


def _to_muon_matrices(key: str, arr):
    """Reshape dense weights to ``[L, d_out, d_in]`` and keep MoE experts as ``[L, E, d_in, d_out]``."""
    if is_expert_key(key, arr):
        return arr
    if arr.ndim == 2:
        return arr[None, :, :]
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        L = arr.shape[0]
        if "o_proj" in key:
            return arr.reshape(L, arr.shape[1], arr.shape[2] * arr.shape[3])
        return arr.reshape(L, arr.shape[1] * arr.shape[2], arr.shape[3])
    raise ValueError(f"Unsupported matrix tensor shape {arr.shape} for {key}")


def _muon_local_sharding_info(arr_nd, orig_arr):
    orig_sh = getattr(orig_arr, "sharding", None)
    if orig_sh is None or getattr(orig_sh, "mesh", None) is None:
        orig_sh = getattr(jax.typeof(orig_arr), "sharding", None)
    if orig_sh is None or getattr(orig_sh, "mesh", None) is None or orig_sh.mesh.size < 1:
        return None, None, None, None
    mesh = orig_sh.mesh
    has_data = ("data" in mesh.axis_names) and (mesh.shape["data"] > 1)
    has_model = ("model" in mesh.axis_names) and (mesh.shape["model"] > 1)
    has_both = ("data" in mesh.axis_names) and ("model" in mesh.axis_names) and (mesh.size > 1)

    if arr_nd.ndim == 4:
        E = arr_nd.shape[1]
        if has_both and (E % mesh.size == 0):
            ax = ("data", "model")
        elif has_data and (E % mesh.shape["data"] == 0):
            ax = "data"
        elif has_model and (E % mesh.shape["model"] == 0):
            ax = "model"
        else:
            ax = None
        return NamedSharding(mesh, P(None, ax, None, None)), ax, mesh, orig_sh

    L = arr_nd.shape[0]
    if has_both and (L % mesh.size == 0):
        ax = ("data", "model")
    elif has_data and (L % mesh.shape["data"] == 0):
        ax = "data"
    elif has_model and (L % mesh.shape["model"] == 0):
        ax = "model"
    else:
        ax = None
    return NamedSharding(mesh, P(ax, None, None)), ax, mesh, orig_sh


def _reshard_muon_local(arr_nd, orig_arr):
    mat_sh, shard_axis, mesh, orig_sh = _muon_local_sharding_info(arr_nd, orig_arr)
    if mat_sh is not None:
        return reshard(arr_nd, mat_sh), orig_sh, shard_axis, mesh
    return arr_nd, None, None, None


def _restore_sharding(arr_nd, orig_shape, orig_sharding):
    out = arr_nd.reshape(orig_shape) if arr_nd.shape != orig_shape else arr_nd
    if orig_sharding is not None:
        return reshard(out, orig_sharding)
    return out


def _init_step(weights):
    first_w = next(iter(weights.values()))
    step0 = jnp.array(0, dtype=jnp.int32)
    sh = getattr(first_w, "sharding", None)
    if sh is not None and getattr(sh, "mesh", None) is not None and sh.mesh.size >= 1:
        step0 = jax.device_put(step0, NamedSharding(sh.mesh, P()))
    return step0


# ---------------------------------------------------------------------------
# 1. BodyWash (Dual-Stream Cross-Gram Spectral Optimizer)
# ---------------------------------------------------------------------------
def init_bodywash_state(weights: dict, momentum_bf16: bool = False) -> dict:
    """Initialize dual-stream BodyWash state (2D/MoE matrix branch + 1D/row AdamW branch)."""
    m_dtype = jnp.bfloat16 if momentum_bf16 else jnp.float32
    state = {"step": _init_step(weights), "muon": {}, "adamw": {}}
    for k, w in weights.items():
        if is_muon_key(k, w):
            state["muon"][k] = {
                "mp": jnp.zeros_like(w, dtype=m_dtype),
                "mn": jnp.zeros_like(w, dtype=m_dtype),
            }
        else:
            state["adamw"][k] = {
                "mp": jnp.zeros_like(w, dtype=jnp.float32),
                "mn": jnp.zeros_like(w, dtype=jnp.float32),
                "v": jnp.zeros_like(w, dtype=jnp.float32),
            }
    return state


def bodywash_step(
    weights: dict,
    grads_primary: dict,
    grads_secondary: dict,
    state: dict,
    *,
    lr_muon=3.5e-5,
    lr_adamw=5e-6,
    kappa: KappaType = 0.5,
    kappa_1d: KappaType | None = None,
    conflict_mode: ConflictMode = "keep_one",
    post_polar_damping: bool = True,
    beta_muon: float = 0.9,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
    polar_steps: int = 5,
    eigh_batch: int | None = None,
) -> tuple[dict, dict, dict]:
    """One dual-stream BodyWash step across dense layers and 4D MoE experts.

    Hyperparameters:
      - ``kappa`` (default ``0.5``): post-polar damping multiplier on conflicting
        modes ``V_-`` (``w_i = kappa * (1 - c_i)``). Set ``kappa=1.0`` for pure
        linear cosine attenuation ``(1 - c_i)``, ``0.8`` for intermediate damping,
        ``0.0`` for hard ``V_+`` projection, or ``"adaptive"`` for matrix-level
        ``0.5 * (1 + c_mat^2)``.
      - ``kappa_1d`` (default ``None`` -> inherits ``kappa``): damping for the
        1D/row-sparse AdamW branch.
      - ``conflict_mode`` (default ``"keep_one"``): ``"keep_one"`` | ``"keep_both"`` | ``"drop_both"``.
    """
    eff_kappa_1d: KappaType = kappa if kappa_1d is None else kappa_1d
    step = state["step"] + jnp.int32(1)
    b_m_f = float(beta_muon)
    inv_bc_b1 = jnp.float32(1.0) / jnp.maximum(
        jnp.float32(1.0) - jnp.float32(b1) ** step.astype(jnp.float32), jnp.float32(1e-6)
    )
    inv_bc_b2 = jnp.float32(1.0) / jnp.maximum(
        jnp.float32(1.0) - jnp.float32(b2) ** step.astype(jnp.float32), jnp.float32(1e-6)
    )

    new_weights = {}
    new_muon = {}
    new_adamw = {}
    upd_sq_sum = jnp.array(0.0, dtype=jnp.float32)
    cos_sum = jnp.array(0.0, dtype=jnp.float32)
    pos_eig_sum = jnp.array(0.0, dtype=jnp.float32)
    neg_ener_sum = jnp.array(0.0, dtype=jnp.float32)
    wp_mean_sum = jnp.array(0.0, dtype=jnp.float32)
    mat_count = 0

    # Fast exact multi-projection batched eigh for 4D MoE expert tensors (zero copy)
    handled_keys: set[str] = set()
    target_eigh_batch = int(os.environ.get("BW_EIGH_BATCH", "384")) if eigh_batch is None else int(eigh_batch)
    if target_eigh_batch > 32:
        exp_groups = defaultdict(list)
        for k, w in weights.items():
            if k in state["muon"] and is_expert_key(k, w):
                st = state["muon"][k]
                gp_nd, _, sax, msh = _reshard_muon_local(_to_muon_matrices(k, grads_primary[k]), w)
                L_g, E_g, d1, d2 = gp_nd.shape
                gkey = (L_g, E_g, max(d1, d2), min(d1, d2), sax, id(msh), st["mp"].dtype, w.dtype)
                exp_groups[gkey].append(k)

        for gkey, klist in exp_groups.items():
            L_g, E_g, _, tall_n, sax, _, m_dtype_g, w_dtype_g = gkey
            P_cnt = len(klist)
            W_list, Gp_list, Gn_list, Mp_list, Mn_list = [], [], [], [], []
            orig_shapes, orig_shs, tr_flags, aspects = [], [], [], []
            mesh_g = None

            for k in klist:
                w = weights[k]
                st = state["muon"][k]
                W_nd, osh, _, msh_k = _reshard_muon_local(_to_muon_matrices(k, w), w)
                Gp_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, grads_primary[k]), w)
                Gn_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, grads_secondary[k]), w)
                Mp_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, st["mp"]), w)
                Mn_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, st["mn"]), w)
                mesh_g = msh_k
                d_in_k, d_out_k = Gp_nd.shape[-2], Gp_nd.shape[-1]
                W_list.append(W_nd)
                Gp_list.append(Gp_nd)
                Gn_list.append(Gn_nd)
                Mp_list.append(Mp_nd)
                Mn_list.append(Mn_nd)
                orig_shapes.append(w.shape)
                orig_shs.append(osh)
                tr_flags.append(d_in_k < d_out_k)
                aspects.append(float(max(1.0, d_out_k / float(d_in_k)) ** 0.5))

            n_chips_e = 1
            if mesh_g is not None and sax is not None:
                if isinstance(sax, tuple):
                    for ax in sax:
                        n_chips_e *= mesh_g.shape[ax]
                else:
                    n_chips_e = mesh_g.shape[sax]
            E_loc = E_g // n_chips_e
            L_chunk = 1
            for lc in range(1, L_g + 1):
                if L_g % lc == 0 and (lc * P_cnt * E_loc) <= target_eigh_batch:
                    L_chunk = lc
            n_chunks = L_g // L_chunk
            tr_tuple = tuple(tr_flags)
            asp_tuple = tuple(aspects)

            def _scan_experts_batched(W_tup, Gp_tup, Gn_tup, Mp_tup, Mn_tup, lr_s):
                rsh = lambda a: a.reshape((n_chunks, L_chunk, E_loc) + a.shape[2:])
                W_ch = tuple(rsh(a) for a in W_tup)
                Gp_ch = tuple(rsh(a) for a in Gp_tup)
                Gn_ch = tuple(rsh(a) for a in Gn_tup)
                Mp_ch = tuple(rsh(a) for a in Mp_tup)
                Mn_ch = tuple(rsh(a) for a in Mn_tup)

                def _make_pre(tr_flag):
                    def _pre(Gp_in, Gn_in, Mp_in, Mn_in):
                        Mp_new = jnp.float32(b_m_f) * Mp_in.astype(jnp.float32) + jnp.float32(1.0 - b_m_f) * Gp_in.astype(jnp.float32)
                        Mn_new = jnp.float32(b_m_f) * Mn_in.astype(jnp.float32) + jnp.float32(1.0 - b_m_f) * Gn_in.astype(jnp.float32)
                        dot = jnp.sum(Mp_new * Mn_new)
                        cos = (
                            dot
                            * jax.lax.rsqrt(jnp.maximum(jnp.sum(Mp_new * Mp_new), jnp.float32(1e-30)))
                            * jax.lax.rsqrt(jnp.maximum(jnp.sum(Mn_new * Mn_new), jnp.float32(1e-30)))
                        )
                        Mp_t = Mp_new.T if tr_flag else Mp_new
                        Mn_t = Mn_new.T if tr_flag else Mn_new
                        Gc = Mp_t.T @ Mn_t
                        S = jnp.float32(0.5) * (Gc + Gc.T)
                        return Mp_t, Mn_t, S, cos

                    return _pre

                def _make_post(tr_flag, asp_val):
                    asp_s = jnp.float32(asp_val)

                    def _post(W_in, Mp_t, Mn_t, cos, ev, evec):
                        O_t, st_m = bodywash_matrix_update_from_eigh(
                            Mp_t,
                            Mn_t,
                            ev,
                            evec,
                            cos,
                            kappa=kappa,
                            conflict_mode=conflict_mode,
                            post_polar_damping=post_polar_damping,
                            polar_steps=polar_steps,
                        )
                        O_orig = O_t.T if tr_flag else O_t
                        delta_e = (-lr_s * asp_s) * O_orig.astype(w_dtype_g).astype(jnp.float32)
                        w_new_e = W_in.astype(jnp.float32) * (jnp.float32(1.0) - lr_s * jnp.float32(weight_decay)) + delta_e
                        usq_e = jnp.sum(delta_e * delta_e)
                        mp_o = (Mp_t.T if tr_flag else Mp_t).astype(m_dtype_g)
                        mn_o = (Mn_t.T if tr_flag else Mn_t).astype(m_dtype_g)
                        return (
                            mp_o,
                            mn_o,
                            w_new_e.astype(w_dtype_g),
                            usq_e,
                            st_m["pos_eig_frac"],
                            st_m["neg_energy_frac"],
                            st_m["wp_mean"],
                        )

                    return _post

                def _chunk_step(carry, xs):
                    wc_tup, gpc_tup, gnc_tup, mpc_tup, mnc_tup = xs
                    mp_t_list, mn_t_list, s_list, cos_list = [], [], [], []
                    for p_idx in range(P_cnt):
                        pre_fn = _make_pre(tr_tuple[p_idx])
                        _, (mpt, mnt, sp, cp) = jax.lax.scan(
                            lambda c, y: (c, jax.vmap(pre_fn)(*y)),
                            None,
                            (gpc_tup[p_idx], gnc_tup[p_idx], mpc_tup[p_idx], mnc_tup[p_idx]),
                        )
                        mp_t_list.append(mpt)
                        mn_t_list.append(mnt)
                        s_list.append(sp.reshape(L_chunk * E_loc, tall_n, tall_n))
                        cos_list.append(cp)

                    # Fused batched eigh across P_cnt * L_chunk * E_loc expert matrices
                    S_all = jnp.concatenate(s_list, axis=0)
                    ev_all, evec_all = jax.vmap(safe_eigh_sym)(S_all)
                    ev_p = ev_all.reshape(P_cnt, L_chunk, E_loc, tall_n)
                    evec_p = evec_all.reshape(P_cnt, L_chunk, E_loc, tall_n, tall_n)

                    mp_o_list, mn_o_list, wn_o_list = [], [], []
                    usq_list, pf_list, nef_list, wp_list = [], [], [], []
                    for p_idx in range(P_cnt):
                        post_fn = _make_post(tr_tuple[p_idx], asp_tuple[p_idx])
                        _, (mpo, mno, wno, usq, pf, nef, wp) = jax.lax.scan(
                            lambda c, y: (c, jax.vmap(post_fn)(*y)),
                            None,
                            (wc_tup[p_idx], mp_t_list[p_idx], mn_t_list[p_idx], cos_list[p_idx], ev_p[p_idx], evec_p[p_idx]),
                        )
                        mp_o_list.append(mpo)
                        mn_o_list.append(mno)
                        wn_o_list.append(wno)
                        usq_list.append(usq)
                        pf_list.append(pf)
                        nef_list.append(nef)
                        wp_list.append(wp)

                    return carry, (
                        tuple(mp_o_list),
                        tuple(mn_o_list),
                        tuple(wn_o_list),
                        jnp.stack(usq_list, axis=0),
                        jnp.stack(cos_list, axis=0),
                        jnp.stack(pf_list, axis=0),
                        jnp.stack(nef_list, axis=0),
                        jnp.stack(wp_list, axis=0),
                    )

                _, (mp_out_ch, mn_out_ch, wn_out_ch, usq_all, cos_all, pf_all, nef_all, wp_all) = jax.lax.scan(
                    _chunk_step, None, (W_ch, Gp_ch, Gn_ch, Mp_ch, Mn_ch)
                )
                unrsh = lambda a: a.reshape((L_g, E_loc) + a.shape[3:])
                st_shape = (P_cnt * L_g, E_loc)
                return (
                    tuple(unrsh(a) for a in mp_out_ch),
                    tuple(unrsh(a) for a in mn_out_ch),
                    tuple(unrsh(a) for a in wn_out_ch),
                    usq_all.transpose(1, 0, 2, 3).reshape(st_shape),
                    cos_all.transpose(1, 0, 2, 3).reshape(st_shape),
                    pf_all.transpose(1, 0, 2, 3).reshape(st_shape),
                    nef_all.transpose(1, 0, 2, 3).reshape(st_shape),
                    wp_all.transpose(1, 0, 2, 3).reshape(st_shape),
                )

            lr_arr_g = jnp.asarray(lr_muon, dtype=jnp.float32)
            if mesh_g is not None and sax is not None:
                ms = P(None, sax, None, None)
                ms_tup = tuple(ms for _ in range(P_cnt))
                vs = P(None, sax)
                lr_sh_g = reshard(lr_arr_g, NamedSharding(mesh_g, P()))
                bo = jax.shard_map(
                    _scan_experts_batched,
                    mesh=mesh_g,
                    in_specs=(ms_tup, ms_tup, ms_tup, ms_tup, ms_tup, P()),
                    out_specs=(ms_tup, ms_tup, ms_tup, vs, vs, vs, vs, vs),
                )(tuple(W_list), tuple(Gp_list), tuple(Gn_list), tuple(Mp_list), tuple(Mn_list), lr_sh_g)
            else:
                bo = _scan_experts_batched(
                    tuple(W_list), tuple(Gp_list), tuple(Gn_list), tuple(Mp_list), tuple(Mn_list), lr_arr_g
                )

            mp_tup_o, mn_tup_o, wn_tup_o, usq_v, cos_v, pf_v, nef_v, wp_v = bo
            mat_count += P_cnt * L_g * E_g
            cos_sum = cos_sum + cos_v.sum()
            pos_eig_sum = pos_eig_sum + pf_v.sum()
            neg_ener_sum = neg_ener_sum + nef_v.sum()
            wp_mean_sum = wp_mean_sum + wp_v.sum()
            upd_sq_sum = upd_sq_sum + usq_v.sum()
            for i, k in enumerate(klist):
                new_muon[k] = {
                    "mp": _restore_sharding(mp_tup_o[i], orig_shapes[i], orig_shs[i]),
                    "mn": _restore_sharding(mn_tup_o[i], orig_shapes[i], orig_shs[i]),
                }
                new_weights[k] = _restore_sharding(wn_tup_o[i], orig_shapes[i], orig_shs[i])
                handled_keys.add(k)

    # Dense 2D/3D matrix branch + any unbatched 4D experts + 1D/row-sparse AdamW branch
    for k, w in weights.items():
        if k in handled_keys:
            continue
        if k in state["muon"]:
            st = state["muon"][k]
            m_dtype = st["mp"].dtype
            orig_shape = w.shape
            is_exp = is_expert_key(k, w)
            gp_raw = grads_primary[k] if is_exp else grads_primary[k].astype(jnp.float32)
            gn_raw = grads_secondary[k] if is_exp else grads_secondary[k].astype(jnp.float32)
            Gp_nd, orig_sh, shard_axis, mesh = _reshard_muon_local(_to_muon_matrices(k, gp_raw), w)
            Gn_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, gn_raw), w)
            Mp_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, st["mp"]), w)
            Mn_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, st["mn"]), w)

            if is_exp:
                W_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, w), w)
                d_in_k, d_out_k = Gp_nd.shape[-2], Gp_nd.shape[-1]
            else:
                d_out_k, d_in_k = Gp_nd.shape[-2], Gp_nd.shape[-1]
            aspect_f = float(max(1.0, d_out_k / float(d_in_k)) ** 0.5)

            def _per_mat_bw(Gp_in, Gn_in, Mp_in, Mn_in):
                Mp_new = jnp.float32(b_m_f) * Mp_in.astype(jnp.float32) + jnp.float32(1.0 - b_m_f) * Gp_in.astype(jnp.float32)
                Mn_new = jnp.float32(b_m_f) * Mn_in.astype(jnp.float32) + jnp.float32(1.0 - b_m_f) * Gn_in.astype(jnp.float32)
                O_out, st_m = bodywash_matrix_update(
                    Mp_new,
                    Mn_new,
                    kappa=kappa,
                    conflict_mode=conflict_mode,
                    post_polar_damping=post_polar_damping,
                    polar_steps=polar_steps,
                    return_stats=True,
                )
                return (
                    Mp_new.astype(m_dtype),
                    Mn_new.astype(m_dtype),
                    O_out.astype(w.dtype),
                    st_m["cos_mat"],
                    st_m["pos_eig_frac"],
                    st_m["neg_energy_frac"],
                    st_m["wp_mean"],
                )

            if is_exp:
                def _scan_experts(W_4, Gp_4, Gn_4, Mp_4, Mn_4, lr_s):
                    def _per_exp(W_in, Gp_in, Gn_in, Mp_in, Mn_in):
                        Mp_o, Mn_o, O_o, cos_o, pf_o, nef_o, wp_o = _per_mat_bw(Gp_in, Gn_in, Mp_in, Mn_in)
                        delta_e = (-lr_s * jnp.float32(aspect_f)) * O_o.astype(jnp.float32)
                        w_new_e = W_in.astype(jnp.float32) * (jnp.float32(1.0) - lr_s * jnp.float32(weight_decay)) + delta_e
                        return Mp_o, Mn_o, w_new_e.astype(w.dtype), jnp.sum(delta_e * delta_e), cos_o, pf_o, nef_o, wp_o

                    _, outs = jax.lax.scan(
                        lambda c, xs: (c, jax.vmap(_per_exp)(*xs)),
                        None,
                        (W_4, Gp_4, Gn_4, Mp_4, Mn_4),
                    )
                    return outs

                lr_arr = jnp.asarray(lr_muon, dtype=jnp.float32)
                if mesh is not None and shard_axis is not None:
                    ms = P(None, shard_axis, None, None)
                    vs = P(None, shard_axis)
                    lr_sh = reshard(lr_arr, NamedSharding(mesh, P()))
                    Mp_new_nd, Mn_new_nd, W_new_nd, usq_v, cos_v, pf_v, nef_v, wp_v = jax.shard_map(
                        _scan_experts,
                        mesh=mesh,
                        in_specs=(ms, ms, ms, ms, ms, P()),
                        out_specs=(ms, ms, ms, vs, vs, vs, vs, vs),
                    )(W_nd, Gp_nd, Gn_nd, Mp_nd, Mn_nd, lr_sh)
                else:
                    Mp_new_nd, Mn_new_nd, W_new_nd, usq_v, cos_v, pf_v, nef_v, wp_v = _scan_experts(
                        W_nd, Gp_nd, Gn_nd, Mp_nd, Mn_nd, lr_arr
                    )
                mat_count += int(Gp_nd.shape[0] * Gp_nd.shape[1])
                cos_sum = cos_sum + cos_v.sum()
                pos_eig_sum = pos_eig_sum + pf_v.sum()
                neg_ener_sum = neg_ener_sum + nef_v.sum()
                wp_mean_sum = wp_mean_sum + wp_v.sum()
                upd_sq_sum = upd_sq_sum + usq_v.sum()
                new_muon[k] = {
                    "mp": _restore_sharding(Mp_new_nd, orig_shape, orig_sh),
                    "mn": _restore_sharding(Mn_new_nd, orig_shape, orig_sh),
                }
                new_weights[k] = _restore_sharding(W_new_nd, orig_shape, orig_sh)
            else:
                batch_bw = jax.vmap(_per_mat_bw)
                if mesh is not None and shard_axis is not None:
                    ms = P(shard_axis, None, None)
                    vs = P(shard_axis)
                    Mp_new_nd, Mn_new_nd, O_new_nd, cos_v, pf_v, nef_v, wp_v = jax.shard_map(
                        batch_bw,
                        mesh=mesh,
                        in_specs=(ms, ms, ms, ms),
                        out_specs=(ms, ms, ms, vs, vs, vs, vs),
                    )(Gp_nd, Gn_nd, Mp_nd, Mn_nd)
                else:
                    Mp_new_nd, Mn_new_nd, O_new_nd, cos_v, pf_v, nef_v, wp_v = batch_bw(
                        Gp_nd, Gn_nd, Mp_nd, Mn_nd
                    )
                mat_count += int(Gp_nd.shape[0])
                cos_sum = cos_sum + cos_v.sum()
                pos_eig_sum = pos_eig_sum + pf_v.sum()
                neg_ener_sum = neg_ener_sum + nef_v.sum()
                wp_mean_sum = wp_mean_sum + wp_v.sum()
                new_muon[k] = {
                    "mp": _restore_sharding(Mp_new_nd, orig_shape, orig_sh),
                    "mn": _restore_sharding(Mn_new_nd, orig_shape, orig_sh),
                }
                O_restored = _restore_sharding(O_new_nd, orig_shape, orig_sh).astype(jnp.float32)
                delta = (-lr_muon * jnp.float32(aspect_f)) * O_restored
                w_new = w.astype(jnp.float32) * (jnp.float32(1.0) - lr_muon * jnp.float32(weight_decay)) + delta
                upd_sq_sum = upd_sq_sum + jnp.sum(delta * delta)
                new_weights[k] = w_new.astype(w.dtype)
        else:
            gp = grads_primary[k].astype(jnp.float32)
            gn = grads_secondary[k].astype(jnp.float32)
            st = state["adamw"][k]
            mp_new = jnp.float32(b1) * st["mp"] + jnp.float32(1.0 - b1) * gp
            mn_new = jnp.float32(b1) * st["mn"] + jnp.float32(1.0 - b1) * gn
            m_eff = bodywash_vector_update(
                mp_new,
                mn_new,
                kappa=eff_kappa_1d,
                conflict_mode=conflict_mode,
                post_polar_damping=post_polar_damping,
                is_row_matrix=is_vocab_or_router_key(k, w),
            )
            v_new = jnp.float32(b2) * st["v"] + jnp.float32(1.0 - b2) * (gp * gp + gn * gn)
            m_hat = m_eff * inv_bc_b1
            v_hat = v_new * inv_bc_b2
            delta = -lr_adamw * m_hat / (jnp.sqrt(jnp.maximum(v_hat, jnp.float32(0.0))) + jnp.float32(eps))
            wd_factor = 0.0 if ("norm" in k.lower() or "bias" in k.lower()) else weight_decay
            w_new = w.astype(jnp.float32) * (jnp.float32(1.0) - lr_adamw * jnp.float32(wd_factor)) + delta
            upd_sq_sum = upd_sq_sum + jnp.sum(delta * delta)
            new_weights[k] = w_new.astype(w.dtype)
            new_adamw[k] = {"mp": mp_new, "mn": mn_new, "v": v_new}

    denom = float(max(mat_count, 1))
    new_state = {"step": step, "muon": new_muon, "adamw": new_adamw}
    metrics = {
        "update_norm": jnp.sqrt(upd_sq_sum),
        "bw_cos_mean": cos_sum / jnp.float32(denom),
        "bw_pos_eig_frac": pos_eig_sum / jnp.float32(denom),
        "bw_neg_energy_frac": neg_ener_sum / jnp.float32(denom),
        "bw_wp_mean": wp_mean_sum / jnp.float32(denom),
    }
    return new_weights, new_state, metrics


# ---------------------------------------------------------------------------
# 2. Hybrid Muon + AdamW Baseline (for plain Muon and SC + Muon)
# ---------------------------------------------------------------------------
def init_muon_state(weights: dict) -> dict:
    """Initialize single-stream hybrid Muon + AdamW state."""
    state = {"step": _init_step(weights), "muon": {}, "adamw": {}}
    for k, w in weights.items():
        if is_muon_key(k, w):
            state["muon"][k] = {"m": jnp.zeros_like(w, dtype=jnp.float32)}
        else:
            state["adamw"][k] = {
                "m": jnp.zeros_like(w, dtype=jnp.float32),
                "v": jnp.zeros_like(w, dtype=jnp.float32),
            }
    return state


def muon_step(
    weights: dict,
    grads: dict,
    state: dict,
    *,
    lr_muon=2.5e-5,
    lr_adamw=5e-6,
    beta_muon: float = 0.9,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
    polar_steps: int = 5,
) -> tuple[dict, dict, dict]:
    """One chip-local hybrid Muon (dense + 4D MoE experts) + AdamW step."""
    step = state["step"] + jnp.int32(1)
    b_m_f = float(beta_muon)
    new_weights = {}
    new_muon = {}
    new_adamw = {}
    upd_sq_sum = jnp.array(0.0, dtype=jnp.float32)

    for k, w in weights.items():
        g = grads[k].astype(jnp.float32)
        if k in state["muon"]:
            st = state["muon"][k]
            orig_shape = w.shape
            is_exp = is_expert_key(k, w)
            G_nd, orig_sh, shard_axis, mesh = _reshard_muon_local(_to_muon_matrices(k, g), w)
            M_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, st["m"]), w)
            if is_exp:
                d_in_k, d_out_k = G_nd.shape[-2], G_nd.shape[-1]
            else:
                d_out_k, d_in_k = G_nd.shape[-2], G_nd.shape[-1]
            aspect_f = float(max(1.0, d_out_k / float(d_in_k)) ** 0.5)

            def _per_mat(G_l, M_l):
                M_new = jnp.float32(b_m_f) * M_l + jnp.float32(1.0 - b_m_f) * G_l
                O_new = newton_schulz_polar(M_new, steps=polar_steps)
                return M_new, O_new

            batch_fn = jax.vmap(_per_mat)
            if G_nd.ndim == 4:
                L_4d = int(G_nd.shape[0])
                ch_L = math.gcd(L_4d, 12) if L_4d >= 4 else 1
                n_ch = L_4d // ch_L

                def _chunk_4d(G_c, M_c):
                    cL, eL = G_c.shape[0], G_c.shape[1]
                    flat = lambda x: x.reshape((cL * eL,) + x.shape[2:])
                    M_r, O_r = batch_fn(flat(G_c), flat(M_c))
                    return M_r.reshape((cL, eL) + M_r.shape[1:]), O_r.reshape((cL, eL) + O_r.shape[1:])

                if mesh is not None and shard_axis is not None:
                    c4_spec = P(None, shard_axis, None, None)
                    run_chunk = jax.shard_map(_chunk_4d, mesh=mesh, in_specs=(c4_spec, c4_spec), out_specs=(c4_spec, c4_spec))
                else:
                    run_chunk = _chunk_4d
                c_resh = lambda x: x.reshape((n_ch, ch_L) + x.shape[1:])
                _, (M_ch, O_ch) = jax.lax.scan(lambda _, xs: (None, run_chunk(xs[0], xs[1])), None, (c_resh(G_nd), c_resh(M_nd)))
                M_new_nd = M_ch.reshape((L_4d,) + M_ch.shape[2:])
                O_new_nd = O_ch.reshape((L_4d,) + O_ch.shape[2:])
            else:
                if mesh is not None and shard_axis is not None:
                    ms = P(shard_axis, None, None)
                    M_new_nd, O_new_nd = jax.shard_map(batch_fn, mesh=mesh, in_specs=(ms, ms), out_specs=(ms, ms))(G_nd, M_nd)
                else:
                    M_new_nd, O_new_nd = batch_fn(G_nd, M_nd)

            M_new = _restore_sharding(M_new_nd, orig_shape, orig_sh)
            O_restored = _restore_sharding(O_new_nd, orig_shape, orig_sh)
            delta = (-lr_muon * jnp.float32(aspect_f)) * O_restored
            w_new = w.astype(jnp.float32) * (jnp.float32(1.0) - lr_muon * jnp.float32(weight_decay)) + delta
            upd_sq_sum = upd_sq_sum + jnp.sum(delta * delta)
            new_weights[k] = w_new.astype(w.dtype)
            new_muon[k] = {"m": M_new}
        else:
            st = state["adamw"][k]
            m_new = jnp.float32(b1) * st["m"] + jnp.float32(1.0 - b1) * g
            v_new = jnp.float32(b2) * st["v"] + jnp.float32(1.0 - b2) * (g * g)
            m_hat = m_new / (jnp.float32(1.0) - jnp.float32(b1) ** step.astype(jnp.float32))
            v_hat = v_new / (jnp.float32(1.0) - jnp.float32(b2) ** step.astype(jnp.float32))
            delta = -lr_adamw * m_hat / (jnp.sqrt(jnp.maximum(v_hat, jnp.float32(0.0))) + jnp.float32(eps))
            wd_factor = 0.0 if ("norm" in k.lower() or "bias" in k.lower()) else weight_decay
            w_new = w.astype(jnp.float32) * (jnp.float32(1.0) - lr_adamw * jnp.float32(wd_factor)) + delta
            upd_sq_sum = upd_sq_sum + jnp.sum(delta * delta)
            new_weights[k] = w_new.astype(w.dtype)
            new_adamw[k] = {"m": m_new, "v": v_new}

    return new_weights, {"step": step, "muon": new_muon, "adamw": new_adamw}, {"update_norm": jnp.sqrt(upd_sq_sum)}


# ---------------------------------------------------------------------------
# 3. Dual-Stream PCGrad + Muon/AdamW Baseline (Symmetric & Asymmetric)
# ---------------------------------------------------------------------------
def init_pcgrad_state(weights: dict, momentum_bf16: bool = False) -> dict:
    """Initialize state for Dual-Stream PCGrad + Muon/AdamW baseline."""
    return init_bodywash_state(weights, momentum_bf16=momentum_bf16)


def pcgrad_step(
    weights: dict,
    grads_primary: dict,
    grads_secondary: dict,
    state: dict,
    *,
    lr_muon=1.25e-5,
    lr_adamw=5e-6,
    beta_muon: float = 0.9,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
    polar_steps: int = 5,
    symmetric: bool = True,
) -> tuple[dict, dict, dict]:
    """Per-matrix Dual-Stream PCGrad + Muon/AdamW baseline (symmetric or asymmetric)."""
    step = state["step"] + jnp.int32(1)
    b_m_f = float(beta_muon)
    new_weights = {}
    new_muon = {}
    new_adamw = {}
    upd_sq_sum = jnp.array(0.0, dtype=jnp.float32)
    cos_sum = jnp.array(0.0, dtype=jnp.float32)
    conf_sum = jnp.array(0.0, dtype=jnp.float32)
    mat_count = 0

    for k, w in weights.items():
        if k in state["muon"]:
            st = state["muon"][k]
            orig_shape = w.shape
            is_exp = is_expert_key(k, w)
            gp_raw = grads_primary[k] if is_exp else grads_primary[k].astype(jnp.float32)
            gn_raw = grads_secondary[k] if is_exp else grads_secondary[k].astype(jnp.float32)
            Gp_nd, orig_sh, shard_axis, mesh = _reshard_muon_local(_to_muon_matrices(k, gp_raw), w)
            Gn_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, gn_raw), w)
            Mp_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, st["mp"]), w)
            Mn_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, st["mn"]), w)
            if is_exp:
                W_nd, _, _, _ = _reshard_muon_local(_to_muon_matrices(k, w), w)
                d_in_k, d_out_k = Gp_nd.shape[-2], Gp_nd.shape[-1]
            else:
                d_out_k, d_in_k = Gp_nd.shape[-2], Gp_nd.shape[-1]
            aspect_f = float(max(1.0, d_out_k / float(d_in_k)) ** 0.5)
            m_dtype = st["mp"].dtype

            def _per_mat_pcgrad(Gp_l, Gn_l, Mp_l, Mn_l):
                Mp_new = jnp.float32(b_m_f) * Mp_l.astype(jnp.float32) + jnp.float32(1.0 - b_m_f) * Gp_l.astype(jnp.float32)
                Mn_new = jnp.float32(b_m_f) * Mn_l.astype(jnp.float32) + jnp.float32(1.0 - b_m_f) * Gn_l.astype(jnp.float32)
                dot = jnp.sum(Mp_new * Mn_new)
                np2 = jnp.sum(Mp_new * Mp_new)
                nn2 = jnp.sum(Mn_new * Mn_new)
                cos = dot / jnp.sqrt(jnp.maximum(np2 * nn2, jnp.float32(1e-24)))
                if symmetric:
                    both_nz = (np2 > jnp.float32(1e-20)) & (nn2 > jnp.float32(1e-20))
                    neg_dot = jnp.minimum(dot, jnp.float32(0.0))
                    scale_n = jnp.where(both_nz, neg_dot / jnp.maximum(np2, jnp.float32(1e-20)), jnp.float32(0.0))
                    scale_p = jnp.where(both_nz, neg_dot / jnp.maximum(nn2, jnp.float32(1e-20)), jnp.float32(0.0))
                    M_eff = (Mp_new - scale_p * Mn_new) + (Mn_new - scale_n * Mp_new)
                else:
                    inv_np = jax.lax.rsqrt(jnp.maximum(np2, jnp.float32(1e-20)))
                    proj_s = jnp.minimum(dot * inv_np, jnp.float32(0.0))
                    scale = jnp.where(np2 > jnp.float32(1e-20), proj_s * inv_np, jnp.float32(0.0))
                    M_eff = Mp_new + (Mn_new - scale * Mp_new)
                O_new = jnp.where(
                    jnp.sum(M_eff * M_eff) > jnp.float32(1e-30),
                    newton_schulz_polar(M_eff, steps=polar_steps),
                    jnp.zeros_like(M_eff),
                )
                O_new = jnp.where(jnp.isfinite(O_new), O_new, jnp.zeros_like(O_new))
                return Mp_new.astype(m_dtype), Mn_new.astype(m_dtype), O_new.astype(w.dtype), cos, (dot < 0.0).astype(jnp.float32)

            if is_exp:
                def _scan_exp(W_4, Gp_4, Gn_4, Mp_4, Mn_4, lr_s):
                    def _per_e(W_in, Gp_in, Gn_in, Mp_in, Mn_in):
                        Mp_o, Mn_o, O_o, cos_o, conf_o = _per_mat_pcgrad(Gp_in, Gn_in, Mp_in, Mn_in)
                        delta_e = (-lr_s * jnp.float32(aspect_f)) * O_o.astype(jnp.float32)
                        w_new_e = W_in.astype(jnp.float32) * (jnp.float32(1.0) - lr_s * jnp.float32(weight_decay)) + delta_e
                        return Mp_o, Mn_o, w_new_e.astype(w.dtype), jnp.sum(delta_e * delta_e), cos_o, conf_o

                    _, outs = jax.lax.scan(lambda c, xs: (c, jax.vmap(_per_e)(*xs)), None, (W_4, Gp_4, Gn_4, Mp_4, Mn_4))
                    return outs

                lr_arr = jnp.asarray(lr_muon, dtype=jnp.float32)
                if mesh is not None and shard_axis is not None:
                    ms = P(None, shard_axis, None, None)
                    vs = P(None, shard_axis)
                    lr_sh = reshard(lr_arr, NamedSharding(mesh, P()))
                    Mp_new_nd, Mn_new_nd, W_new_nd, usq_v, cos_v, conf_v = jax.shard_map(
                        _scan_exp,
                        mesh=mesh,
                        in_specs=(ms, ms, ms, ms, ms, P()),
                        out_specs=(ms, ms, ms, vs, vs, vs),
                    )(W_nd, Gp_nd, Gn_nd, Mp_nd, Mn_nd, lr_sh)
                else:
                    Mp_new_nd, Mn_new_nd, W_new_nd, usq_v, cos_v, conf_v = _scan_exp(W_nd, Gp_nd, Gn_nd, Mp_nd, Mn_nd, lr_arr)
                mat_count += int(Gp_nd.shape[0] * Gp_nd.shape[1])
                cos_sum = cos_sum + cos_v.sum()
                conf_sum = conf_sum + conf_v.sum()
                upd_sq_sum = upd_sq_sum + usq_v.sum()
                new_weights[k] = _restore_sharding(W_new_nd, orig_shape, orig_sh)
                new_muon[k] = {
                    "mp": _restore_sharding(Mp_new_nd, orig_shape, orig_sh),
                    "mn": _restore_sharding(Mn_new_nd, orig_shape, orig_sh),
                }
            else:
                batch_pc = jax.vmap(_per_mat_pcgrad)
                if mesh is not None and shard_axis is not None:
                    ms = P(shard_axis, None, None)
                    vs = P(shard_axis)
                    Mp_new_nd, Mn_new_nd, O_new_nd, cos_v, conf_v = jax.shard_map(
                        batch_pc, mesh=mesh, in_specs=(ms, ms, ms, ms), out_specs=(ms, ms, ms, vs, vs)
                    )(Gp_nd, Gn_nd, Mp_nd, Mn_nd)
                else:
                    Mp_new_nd, Mn_new_nd, O_new_nd, cos_v, conf_v = batch_pc(Gp_nd, Gn_nd, Mp_nd, Mn_nd)
                mat_count += int(Gp_nd.shape[0])
                cos_sum = cos_sum + cos_v.sum()
                conf_sum = conf_sum + conf_v.sum()
                O_restored = _restore_sharding(O_new_nd, orig_shape, orig_sh).astype(jnp.float32)
                delta = (-lr_muon * jnp.float32(aspect_f)) * O_restored
                w_new = w.astype(jnp.float32) * (jnp.float32(1.0) - lr_muon * jnp.float32(weight_decay)) + delta
                upd_sq_sum = upd_sq_sum + jnp.sum(delta * delta)
                new_weights[k] = w_new.astype(w.dtype)
                new_muon[k] = {
                    "mp": _restore_sharding(Mp_new_nd, orig_shape, orig_sh),
                    "mn": _restore_sharding(Mn_new_nd, orig_shape, orig_sh),
                }
        else:
            gp = grads_primary[k].astype(jnp.float32)
            gn = grads_secondary[k].astype(jnp.float32)
            st = state["adamw"][k]
            mp_new = jnp.float32(b1) * st["mp"] + jnp.float32(1.0 - b1) * gp
            mn_new = jnp.float32(b1) * st["mn"] + jnp.float32(1.0 - b1) * gn
            dot = jnp.sum(mp_new * mn_new)
            np2 = jnp.sum(mp_new * mp_new)
            nn2 = jnp.sum(mn_new * mn_new)
            if symmetric:
                both_nz = (np2 > jnp.float32(1e-20)) & (nn2 > jnp.float32(1e-20))
                neg_dot = jnp.minimum(dot, jnp.float32(0.0))
                scale_n = jnp.where(both_nz, neg_dot / jnp.maximum(np2, jnp.float32(1e-20)), jnp.float32(0.0))
                scale_p = jnp.where(both_nz, neg_dot / jnp.maximum(nn2, jnp.float32(1e-20)), jnp.float32(0.0))
                m_eff = (mp_new - scale_p * mn_new) + (mn_new - scale_n * mp_new)
            else:
                inv_np = jax.lax.rsqrt(jnp.maximum(np2, jnp.float32(1e-20)))
                proj_s = jnp.minimum(dot * inv_np, jnp.float32(0.0))
                scale = jnp.where(np2 > jnp.float32(1e-20), proj_s * inv_np, jnp.float32(0.0))
                m_eff = mp_new + (mn_new - scale * mp_new)
            g_sum = gp + gn
            v_new = jnp.float32(b2) * st["v"] + jnp.float32(1.0 - b2) * (g_sum * g_sum)
            m_hat = m_eff / (jnp.float32(1.0) - jnp.float32(b1) ** step.astype(jnp.float32))
            v_hat = v_new / (jnp.float32(1.0) - jnp.float32(b2) ** step.astype(jnp.float32))
            delta = -lr_adamw * m_hat / (jnp.sqrt(jnp.maximum(v_hat, jnp.float32(0.0))) + jnp.float32(eps))
            wd_factor = 0.0 if ("norm" in k.lower() or "bias" in k.lower()) else weight_decay
            w_new = w.astype(jnp.float32) * (jnp.float32(1.0) - lr_adamw * jnp.float32(wd_factor)) + delta
            upd_sq_sum = upd_sq_sum + jnp.sum(delta * delta)
            new_weights[k] = w_new.astype(w.dtype)
            new_adamw[k] = {"mp": mp_new, "mn": mn_new, "v": v_new}

    denom = float(max(mat_count, 1))
    return (
        new_weights,
        {"step": step, "muon": new_muon, "adamw": new_adamw},
        {
            "update_norm": jnp.sqrt(upd_sq_sum),
            "pcgrad_cos_mean": cos_sum / jnp.float32(denom),
            "pcgrad_conflict_frac": conf_sum / jnp.float32(denom),
        },
    )
