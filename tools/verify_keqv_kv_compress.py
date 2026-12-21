"""Diamond #2 exactness check: lossless k_eq_v + partial-rotary global-KV compression for Gemma-4-26B-A4B.

Gemma-4 global (full_attention) layers, per HF modeling_gemma4.py + llama.cpp src/models/gemma4.cpp:
    k      = W_k x                         (no v_proj: attention_k_eq_v=True)
    V      = rms_norm(k)                   (v_norm, no weight)
    K      = rope(w_k * rms_norm(k))       (k_norm weight w_k, then proportional RoPE)
    Q      = rope(w_q * rms_norm(W_q x)),  scaling = 1.0
    rope   = NEOX (rotate_half over 512 dims, pairs (i, i+256)); proportional, partial_rotary_factor 0.25:
             inv_freq[i] = theta^(-2i/512) for i < 64, 0 for i >= 64 (llama.cpp: freq_factor 1e30)
             => rotated dims R = {0..63} U {256..319} (128), unrotated N = the other 384 dims, where K_N = w_k,N * V_N.

So K carries only 128 dims of information beyond V. Cache one 640-dim row per KV head, C = [V (512) | K_R (128)],
and build Q' = [Q_N * w_k,N scattered at N, 0 at R (512) | Q_R (128)]:
    Q'.C = sum_N Q_n w_k,n V_n + Q_R.K_R = Q.K,   and V = C[:512] is a prefix view (MLA-style V_is_K_view).
w_k,N can be folded into the q_norm weight (q_norm sits AFTER W_q, so it can NOT be folded into W_q: the RMS of
W_q x would undo any column scaling). With V kept in natural order W_o is untouched; a [V_N | V_R | K_R] layout
needs W_o input columns permuted instead (variant "perm", also checked).

  python scripts/research/verify_keqv_kv_compress.py      (CPU/NumPy only)
"""
from __future__ import annotations

import json
import os

import numpy as np

D_MODEL, HD, NQ, NKV, THETA, PRF, EPS = 2816, 512, 16, 2, 1e6, 0.25, 1e-6
N_ROPE = int(PRF * HD // 2)                       # 64 frequency pairs
R = np.r_[0:N_ROPE, HD // 2:HD // 2 + N_ROPE]      # rotated dims (NEOX pairs i, i+256)
N = np.setdiff1d(np.arange(HD), R)                 # unrotated dims
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../artifacts/research/keqv_kv_compress_verify.json")


def rms(x, w=None):
    y = x * (np.mean(x * x, -1, keepdims=True, dtype=x.dtype) + x.dtype.type(EPS)) ** x.dtype.type(-0.5)
    return y if w is None else y * w


def rope_tables(pos, dt, llamacpp=False):
    i = np.arange(HD // 2)
    if llamacpp:  # theta_i = p * base^(-2i/n_rot) / freq_factor, freq_factor = 1 (i<64) or 1e30
        ff = np.where(i < N_ROPE, 1.0, 1e30)
        ang = pos[:, None] * (THETA ** (-2.0 * i / HD))[None] / ff[None]
    else:         # HF: inv_freq zero-padded
        inv = np.where(i < N_ROPE, THETA ** (-2.0 * i / HD), 0.0)
        ang = pos[:, None] * inv[None]
    return np.cos(ang).astype(dt), np.sin(ang).astype(dt)


def rope(x, cs):  # x [T, H, 512]
    c, s = cs[0][:, None], cs[1][:, None]
    a, b = x[..., :HD // 2], x[..., HD // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], -1)


def attend(Qh, Kc, Vc):
    """Generic causal GQA attention, scaling 1.0. Qh [T,NQ,DK], Kc [T,NKV,DK], Vc [T,NKV,DV] -> [T,NQ,DV]."""
    T, g = Qh.shape[0], NQ // NKV
    out = np.empty((T, NQ, Vc.shape[-1]), Qh.dtype)
    mask = np.triu(np.full((T, T), -np.inf, Qh.dtype), 1)
    S_all = []
    for h in range(NQ):
        S = Qh[:, h] @ Kc[:, h // g].T + mask
        S_all.append(S)
        P = np.exp(S - S.max(-1, keepdims=True))
        out[:, h] = (P / P.sum(-1, keepdims=True)) @ Vc[:, h // g]
    return out, np.stack(S_all)


def run(dt, T=256, seed=0, llamacpp_rope=False, kv_cache_dtype=None):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, D_MODEL)).astype(dt)
    Wq = (rng.standard_normal((NQ * HD, D_MODEL)) / np.sqrt(D_MODEL)).astype(dt)
    Wk = (rng.standard_normal((NKV * HD, D_MODEL)) / np.sqrt(D_MODEL)).astype(dt)
    Wo = (rng.standard_normal((D_MODEL, NQ * HD)) / np.sqrt(NQ * HD)).astype(dt)
    w_q = rng.normal(1.0, 0.5, HD).astype(dt)   # real Gemma norm weights are O(1) with spread; sign flips included
    w_k = rng.normal(1.0, 0.5, HD).astype(dt)
    pos = np.sort(rng.choice(131072, T, replace=False)).astype(np.float64)  # long-context positions
    cs = rope_tables(pos, dt, llamacpp_rope)
    cache = (lambda a: a.astype(kv_cache_dtype).astype(dt)) if kv_cache_dtype else (lambda a: a)

    # ---- reference (HF / llama.cpp graph): separate K and V caches, 2 x 512 per KV head
    q = (x @ Wq.T).reshape(T, NQ, HD)
    k = (x @ Wk.T).reshape(T, NKV, HD)
    Q = rope(rms(q, w_q), cs)
    K = rope(rms(k, w_k), cs)
    V = rms(k)
    O_ref, S_ref = attend(Q, cache(K), cache(V))
    y_ref = O_ref.reshape(T, -1) @ Wo.T

    # fp32 noise floor: the SAME stock graph evaluated in fp64 on the identical (fp32-rounded) inputs
    floor = {}
    if dt == np.float32:
        f = lambda a: a.astype(np.float64)
        cs64 = rope_tables(pos, np.float64, llamacpp_rope)
        q64, k64 = f(x) @ f(Wq).T, f(x) @ f(Wk).T
        q64, k64 = q64.reshape(T, NQ, HD), k64.reshape(T, NKV, HD)
        c64 = (lambda a: a.astype(kv_cache_dtype).astype(np.float64)) if kv_cache_dtype else (lambda a: a)
        O64, _ = attend(rope(rms(q64, f(w_q)), cs64), c64(rope(rms(k64, f(w_k)), cs64)), c64(rms(k64)))
        y64 = O64.reshape(T, -1) @ f(Wo).T
        floor = {"stock_fp32_vs_fp64_attn_out": float(np.abs(O_ref - O64).max()),
                 "stock_fp32_vs_fp64_o_proj": float(np.abs(y_ref - y64).max()), "_O64": O64, "_y64": y64}

    # identity behind the trick: unrotated K dims are exactly w_k * V
    kn_vs_wv = float(np.abs(K[..., N] - w_k[N] * V[..., N]).max())

    # ---- compressed, layout A: C = [V | K_R] (640), V = C[:, :, :512] prefix view, W_o untouched.
    #      w_k folded into the q_norm weight on N dims (graph: q_norm -> rope -> Q' = [Q*1_N | Q_R]).
    C = cache(np.concatenate([V, K[..., R]], -1))
    w_q_fold = w_q.copy()
    w_q_fold[N] = w_q[N] * w_k[N]
    Qf = rope(rms(q, w_q_fold), cs)
    head = Qf.copy()
    head[..., R] = 0
    Qp = np.concatenate([head, Qf[..., R]], -1)
    O_a, S_a = attend(Qp, C, C[..., :HD])
    y_a = O_a.reshape(T, -1) @ Wo.T

    # ---- compressed, layout B ("perm"): C = [V_N | V_R | K_R], W_o input columns permuted per head
    perm = np.r_[N, R]
    Cb = cache(np.concatenate([V[..., perm], K[..., R]], -1))
    Qb = np.concatenate([Qf[..., N], np.zeros_like(Qf[..., R]), Qf[..., R]], -1)
    O_b, S_b = attend(Qb, Cb, Cb[..., :HD])
    Wo_p = Wo.reshape(D_MODEL, NQ, HD)[:, :, perm].reshape(D_MODEL, -1)
    y_b = O_b.reshape(T, -1) @ Wo_p.T

    fin = np.isfinite(S_ref)
    d = lambda a, b: float(np.abs(a - b).max())
    if floor:
        floor["compressedA_fp32_vs_fp64_attn_out"] = d(O_a, floor.pop("_O64"))
        floor["compressedA_fp32_vs_fp64_o_proj"] = d(y_a, floor.pop("_y64"))
    return {"fp32_noise_floor": floor,
        "dtype": np.dtype(dt).name, "kv_cache_dtype": None if kv_cache_dtype is None else np.dtype(kv_cache_dtype).name,
        "rope": "llama.cpp freq_factor 1e30" if llamacpp_rope else "HF zero inv_freq", "T": T,
        "max_pos": float(pos.max()),
        "max_abs_K_N_minus_wk_V_N": kn_vs_wv,
        "A_scores_max_abs_diff": d(S_a[fin], S_ref[fin]), "A_attn_out_max_abs_diff": d(O_a, O_ref),
        "A_o_proj_max_abs_diff": d(y_a, y_ref),
        "B_perm_attn_out_max_abs_diff_unpermuted": d(O_b[..., np.argsort(perm)], O_ref),
        "B_perm_o_proj_max_abs_diff": d(y_b, y_ref),
        "ref_o_proj_abs_max": float(np.abs(y_ref).max()), "ref_scores_abs_max": float(np.abs(S_ref[fin]).max()),
        "cache_elems_per_token_per_layer": {"ref": 2 * NKV * HD, "compressed": NKV * (HD + len(R))},
    }


def main():
    res = {"R_dims": [int(R[0]), int(R[N_ROPE - 1]), int(R[N_ROPE]), int(R[-1])], "n_R": len(R), "n_N": len(N)}
    cases = {
        "fp64_hf": run(np.float64),
        "fp32_hf": run(np.float32),
        "fp32_llamacpp_rope": run(np.float32, llamacpp_rope=True),
        "fp32_hf_seed1_T512": run(np.float32, T=512, seed=1),
    }
    # with an f16 KV cache the two layouts round different numbers (f16(w*V) vs w*f16(V)), so compare each
    # against the unquantised fp32 reference: the compressed path must not be worse than the stock f16 cache.
    f16 = run(np.float32, kv_cache_dtype=np.float16)
    res["cases"] = cases
    res["fp32_with_f16_kv_cache"] = f16
    res["f16_note"] = ("f16-cache case: A/B diffs are vs the stock graph WITH the same f16 cache; both paths carry one "
                       "f16 rounding of different numbers, so this is f16-noise-level, not bitwise")

    # f16 cache error vs exact fp32 for both paths (same seed / inputs as fp32_hf)
    def f16_err():
        dt = np.float32
        rng = np.random.default_rng(0)
        T = 256
        x = rng.standard_normal((T, D_MODEL)).astype(dt)
        Wq = (rng.standard_normal((NQ * HD, D_MODEL)) / np.sqrt(D_MODEL)).astype(dt)
        Wk = (rng.standard_normal((NKV * HD, D_MODEL)) / np.sqrt(D_MODEL)).astype(dt)
        rng.standard_normal((D_MODEL, NQ * HD))
        w_q = rng.normal(1.0, 0.5, HD).astype(dt)
        w_k = rng.normal(1.0, 0.5, HD).astype(dt)
        pos = np.sort(rng.choice(131072, T, replace=False)).astype(np.float64)
        cs = rope_tables(pos, dt)
        h = lambda a: a.astype(np.float16).astype(dt)
        q = (x @ Wq.T).reshape(T, NQ, HD)
        k = (x @ Wk.T).reshape(T, NKV, HD)
        Q, K, V = rope(rms(q, w_q), cs), rope(rms(k, w_k), cs), rms(k)
        O_exact, _ = attend(Q, K, V)
        O_stock16, _ = attend(Q, h(K), h(V))
        w_q_fold = w_q.copy()
        w_q_fold[N] *= w_k[N]
        Qf = rope(rms(q, w_q_fold), cs)
        head = Qf.copy()
        head[..., R] = 0
        C = h(np.concatenate([V, K[..., R]], -1))
        O_c16, _ = attend(np.concatenate([head, Qf[..., R]], -1), C, C[..., :HD])
        return {"stock_f16_cache_vs_exact_fp32": float(np.abs(O_stock16 - O_exact).max()),
                "compressed_f16_cache_vs_exact_fp32": float(np.abs(O_c16 - O_exact).max()),
                "stock_rms_err": float(np.sqrt(np.mean((O_stock16 - O_exact) ** 2))),
                "compressed_rms_err": float(np.sqrt(np.mean((O_c16 - O_exact) ** 2)))}
    res["f16_cache_error_vs_exact_fp32"] = f16_err()

    # fp64: algebraic identity (round-off only). fp32: an absolute 1e-5 bound is below fp32 resolution here
    # (|scores| ~ 135, so 1 ulp ~ 1.5e-5); the criterion is instead "compressed fp32 is no further from the
    # fp64 truth than the stock fp32 graph itself" (x1.5 margin) and relative o_proj error < 1e-5.
    ok = (cases["fp64_hf"]["A_o_proj_max_abs_diff"] < 1e-10 and cases["fp64_hf"]["B_perm_o_proj_max_abs_diff"] < 1e-10
          and all(c["A_o_proj_max_abs_diff"] / c["ref_o_proj_abs_max"] < 1e-5
                  and c["B_perm_o_proj_max_abs_diff"] / c["ref_o_proj_abs_max"] < 1e-5
                  and c["fp32_noise_floor"]["compressedA_fp32_vs_fp64_o_proj"]
                  <= 1.5 * c["fp32_noise_floor"]["stock_fp32_vs_fp64_o_proj"]
                  for k, c in cases.items() if k != "fp64_hf")
          and res["f16_cache_error_vs_exact_fp32"]["compressed_rms_err"]
          <= 1.5 * res["f16_cache_error_vs_exact_fp32"]["stock_rms_err"])
    res["PASS"] = bool(ok)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))
    assert ok, "exactness check failed"


if __name__ == "__main__":
    main()
