"""Runs the real mlx-lm Gemma 4 model with random weights and the 26B-A4B attention geometry.
Works on macOS (Metal) and on Linux (`pip install "mlx[cpu]"`)."""

import mlx.core as mx
import pytest
from mlx_lm.generate import BatchGenerator, generate_step
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache, trim_prompt_cache

from qloth_mlx import enable_keqv
from qloth_mlx.keqv import KeqvAttention

VOCAB = 300


def make_model(**overrides):
    mx.random.seed(0)
    config = dict(
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        vocab_size=VOCAB,
        sliding_window=32,
        use_double_wide_mlp=False,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=32,
        layer_types=["sliding_attention", "full_attention"] * 2,
    )
    model = gemma4_text.Model(gemma4_text.ModelArgs(**{**config, **overrides}))
    for layer in model.layers:  # the identity must hold for any k_norm
        attn = layer.self_attn
        if not attn.has_kv:
            continue
        attn.k_norm.weight = mx.random.uniform(0.02, 0.1, attn.k_norm.weight.shape)
        attn.q_norm.weight = mx.random.uniform(0.5, 1.5, attn.q_norm.weight.shape)
    mx.eval(model.parameters())
    return model


@pytest.fixture(scope="module")
def models():
    stock = make_model()
    keqv = make_model()
    assert enable_keqv(keqv) == 2
    return stock, keqv


def tokens(n, seed=1):
    return mx.random.randint(0, VOCAB, (1, n), key=mx.random.key(seed))


def run(model, ids, chunks, cache=None):
    cache = cache or make_prompt_cache(model)
    out, i = [], 0
    for n in chunks:
        out.append(model(ids[:, i : i + n], cache=cache))
        i += n
    return mx.concatenate(out, axis=1), cache


def global_bytes(cache):
    return sum(c.nbytes for c in cache[1::2])


def test_logits_match_stock_and_cache_is_smaller(models):
    stock, keqv = models
    ids = tokens(300)
    chunks = [200, 64, 5] + [1] * 31  # prefill (fused path), short batch and decode (split path)
    ref, ref_cache = run(stock, ids, chunks)
    out, cache = run(keqv, ids, chunks)
    assert mx.abs(ref).max() > 1  # not degenerate
    assert mx.abs(ref - out).max() < 1e-3
    assert global_bytes(cache) == 0.625 * global_bytes(ref_cache)


@pytest.mark.skipif(mx.default_device() == mx.cpu, reason="the MLX CPU backend has no half-precision gather_mm")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_half_precision_error_is_not_larger_than_stock(models, dtype):
    ids = tokens(1232)
    chunks = [1100, 100] + [1] * 32
    ref, _ = run(models[0], ids, chunks)

    def error(convert):
        model = make_model()
        model.set_dtype(dtype)
        if convert:
            enable_keqv(model)
        out, _ = run(model, ids, chunks)
        return mx.sqrt(mx.mean((out.astype(mx.float32) - ref) ** 2)).item()

    stock, keqv = error(False), error(True)
    print(f"{dtype}: rms logit error stock {stock:.5f} keqv {keqv:.5f}")
    assert 0 < keqv < 1.5 * stock


def test_k_rope_is_really_used(models):
    """Without the rotated dims the logits must change, otherwise the test above proves nothing."""
    _, keqv = models
    ids = tokens(100)
    ref, _ = run(keqv, ids, [99, 1])
    _, cache = run(keqv, ids[:, :99], [99])
    for c in cache[1::2]:
        c.keys = mx.zeros_like(c.keys)
    out = keqv(ids[:, 99:], cache=cache)
    assert mx.abs(ref[:, -1] - out[:, -1]).max() > 1e-2


@pytest.mark.parametrize("bits", [4, 8])
def test_kv_bits(models, bits):
    """--kv-bits stays close to the float cache. mlx-lm alone raises on Gemma 4 at quantized_kv_start."""
    stock, keqv = models
    prompt = tokens(150)[0]

    def logprobs(model, **kwargs):
        cache = make_prompt_cache(model)
        steps = generate_step(prompt, model, max_tokens=8, prompt_cache=cache, quantized_kv_start=100, **kwargs)
        return mx.stack([lp for _, lp in steps]), cache

    ref, ref_cache = logprobs(stock)
    out, cache = logprobs(keqv, kv_bits=bits)
    assert mx.abs(mx.exp(ref[0]) - mx.exp(out[0])).sum() < {4: 0.2, 8: 0.02}[bits]
    # float32 here: 4/8 bits plus scale and bias per 64 values
    assert global_bytes(cache) < 0.625 * global_bytes(ref_cache) * (bits + 1.01) / 32


def test_batched_generation(models):
    stock, keqv = models
    prompts = [tokens(n, seed=n)[0].tolist() for n in (90, 17, 40)]

    def generate(model):
        gen = BatchGenerator(model, stop_tokens=[])
        uids = gen.insert(prompts, [12] * len(prompts))
        out = {u: [] for u in uids}
        while responses := gen.next_generated():
            for r in responses:
                out[r.uid].append(r.token)
        return [out[u] for u in uids]

    ref = generate(stock)
    assert all(len(r) == 12 for r in ref)
    assert generate(keqv) == ref


def test_trim_and_prompt_cache_file(models, tmp_path):
    _, keqv = models
    ids = tokens(30)
    ref, _ = run(keqv, ids, [30])
    _, cache = run(keqv, ids, [25])
    save_prompt_cache(str(tmp_path / "c.safetensors"), cache)
    trim_prompt_cache(cache, 5)
    out, _ = run(keqv, ids[:, 20:], [10], cache)
    assert mx.abs(ref[:, 20:] - out).max() < 1e-3
    loaded = load_prompt_cache(str(tmp_path / "c.safetensors"))
    out, _ = run(keqv, ids[:, 25:], [5], loaded)
    assert mx.abs(ref[:, 25:] - out).max() < 1e-3


@pytest.mark.parametrize(
    "overrides",
    [
        dict(attention_k_eq_v=False),
        dict(num_kv_shared_layers=2),
        dict(rope_parameters={k: {"rope_type": "default", "rope_theta": 1e4} for k in ("full_attention", "sliding_attention")}),
    ],
)
def test_ineligible_models_are_untouched(overrides):
    model = make_model(**overrides)
    with pytest.raises(ValueError):
        enable_keqv(model)
    assert type(model) is gemma4_text.Model
    assert not any(isinstance(l.self_attn, KeqvAttention) for l in model.layers)
