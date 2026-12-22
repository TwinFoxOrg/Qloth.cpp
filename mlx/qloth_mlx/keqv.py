"""Compressed global KV cache for Gemma 4 `k_eq_v` models (26B-A4B / 31B) on mlx-lm.

On a global layer K and V come from the same projection x:

    V = rms_norm(x)            K = rope(w * V)        (w = k_norm weight)

and the partial RoPE rotates only the pairs (i, i + D/2) for i < P. On all other dims
K == w * V, so K only adds the 2P rotated dims. The cache therefore stores
V (512) and K_rope (128) instead of V (512) and K (512): -37.5%.

mlx-lm's KVCache accepts different K and V widths, so quantization, batching, trimming
and prompt-cache files keep working. Prompt-cache files saved without k_eq_v do not load
into a converted model. Only the global attention layers are replaced.
Same math as `QLOTH_KEQV=1` in the llama.cpp patches.
"""

import mlx.core as mx
from mlx_lm.models import gemma4_text
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.cache import RotatingKVCache


class KeqvAttention(gemma4_text.Attention):
    """Global `k_eq_v` attention that caches (K_rope, V) instead of (K, V)."""

    def _rope_dims(self, x):
        p, half = self._n_rot_pairs, self.head_dim // 2
        return mx.concatenate([x[..., :p], x[..., half : half + p]], axis=-1)

    def _restore_keys(self, k_rope, values):
        p, half = self._n_rot_pairs, self.head_dim // 2
        k = values * self._k_scale.astype(values.dtype)
        return mx.concatenate(
            [k_rope[..., :p], k[..., p:half], k_rope[..., p:], k[..., half + p :]], axis=-1
        )

    def __call__(self, x, mask=None, cache=None, shared_kv=None, offset=None):
        # without a cache there is nothing to compress
        if cache is None:
            return super().__call__(x, mask, cache, shared_kv=shared_kv, offset=offset)

        B, L, _ = x.shape
        offset = mx.array(cache.offset)

        queries = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim))
        queries = self.rope(queries.transpose(0, 2, 1, 3), offset=offset)

        x = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_rope = self._rope_dims(self.rope(self.k_norm(x), offset=offset))
        k_rope, values = cache.update_and_fetch(k_rope, self.v_norm(x))

        if hasattr(cache, "bits") or L <= 8:
            output = _split_attention(
                queries * self._k_scale.astype(queries.dtype),
                self._rope_dims(queries),
                k_rope,
                values,
                mask,
                cache,
            )
        else:
            # Prefill: MLX has memory-efficient fused kernels for D == 512, which need the full K.
            # It is a temporary of one layer.
            output = scaled_dot_product_attention(
                queries, self._restore_keys(k_rope, values), values, cache=cache, scale=self.scale, mask=mask
            )

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output), (k_rope, values), offset


def _split_attention(q_v, q_rope, k_rope, values, mask, cache):
    """softmax(q_v @ V^T + q_rope @ K_rope^T) @ V, for dense or quantized caches."""
    B, n_heads, L, D = q_v.shape
    quantized = hasattr(cache, "bits")
    n_kv_heads = (values[0] if quantized else values).shape[1]

    q_v = q_v.reshape(B, n_kv_heads, -1, L, D)
    q_rope = q_rope.reshape(B, n_kv_heads, -1, L, q_rope.shape[-1])

    if quantized:
        k_rope = [a[:, :, None] for a in k_rope]
        values = [a[:, :, None] for a in values]

        def matmul(a, b, transpose):
            return mx.quantized_matmul(
                a, *b, transpose=transpose, group_size=cache.group_size, bits=cache.bits
            )

    else:
        k_rope, values = k_rope[:, :, None], values[:, :, None]

        def matmul(a, b, transpose):
            return a @ (b.swapaxes(-1, -2) if transpose else b)

    scores = matmul(q_v, values, True) + matmul(q_rope, k_rope, True)

    if mask is not None:
        if isinstance(mask, str):  # "causal"
            T = scores.shape[-1]
            mask = mx.arange(T - L, T)[:, None] >= mx.arange(T)[None]
        elif mask.ndim == 4:
            mask = mask[:, :, None]  # [B, 1, L, T] -> [B, 1, 1, L, T]
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask

    output = matmul(mx.softmax(scores, axis=-1, precise=True), values, False)
    return output.reshape(B, n_heads, L, D)


def _keep_float(self, group_size=64, bits=4):
    return self


def enable_keqv(model) -> int:
    """Switch the global layers of a loaded mlx-lm Gemma 4 model to the compressed cache.

    Returns the number of converted layers. Raises ValueError, leaving the model unchanged,
    if the model is not eligible.
    """
    text = getattr(model, "language_model", model)
    if not isinstance(text, gemma4_text.Model):
        raise ValueError(f"not a Gemma 4 model: {type(text).__module__}")
    if not text.args.attention_k_eq_v:
        raise ValueError("the model has separate K and V projections (attention_k_eq_v is false)")
    if text.args.num_kv_shared_layers:
        raise ValueError("shared-KV layers are not supported")

    plan = []
    for layer in text.layers:
        attn = layer.self_attn
        if not attn.use_k_eq_v:
            continue
        freqs = getattr(attn.rope, "_freqs", None)
        if freqs is None:
            raise ValueError("the global RoPE is not partial")
        rotated = mx.isfinite(freqs).tolist()
        p, half = sum(rotated), attn.head_dim // 2
        if len(rotated) != half or not 0 < p < half or not all(rotated[:p]):
            raise ValueError("unexpected RoPE layout")
        i = mx.arange(attn.head_dim) % half
        plan.append((attn, p, mx.where(i < p, 0, attn.k_norm.weight)))

    if not plan:
        raise ValueError("no global layers")

    for attn, p, k_scale in plan:
        # underscore attributes are not treated as parameters by mlx.nn
        attn._n_rot_pairs = p
        attn._k_scale = k_scale
        attn.__class__ = KeqvAttention

    # mlx-lm raises here, so --kv-bits fails on Gemma 4 once quantization starts. The sliding-window
    # caches have a fixed size: keep them in floating point and quantize only the global layers.
    RotatingKVCache.to_quantized = _keep_float
    return len(plan)
