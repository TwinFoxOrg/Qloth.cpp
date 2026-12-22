# Qloth MLX

Gemma 4 `k_eq_v` compressed KV cache for [`mlx-lm`](https://github.com/ml-explore/mlx-lm) on Apple Silicon. Same math as `QLOTH_KEQV=1` in the llama.cpp patches.

On the global layers of Gemma 4 26B-A4B / 31B, K and V come from the same projection, and the partial RoPE rotates only 128 of the 512 dims. The cache stores `V` (512) and the rotated part of `K` (128) instead of `K` and `V` (1024): **-37.5 % global KV**, with the same logits up to rounding.

- `qloth-mlx-serve` is `mlx_lm.server` with this cache. It takes the same arguments and has the same OpenAI-compatible API, batching and prompt cache.
- `--kv-bits 4|8` works on Gemma 4. `mlx-lm` 0.32.2 alone raises `NotImplementedError` once quantization starts, because it cannot quantize the sliding-window caches. Here they stay in floating point (their size is fixed) and the global layers are quantized.
- Prompt-cache files are not interchangeable with plain `mlx-lm`: recreate them.
- `enable_keqv` also makes `RotatingKVCache.to_quantized` a no-op for the whole process.
- Models without `k_eq_v` are served unchanged. `QLOTH_KEQV=0` turns the compression off.

Not included: the MTP drafter, the n-gram cascade and the MoE hot-cache. For the MTP drafter and the n-gram cascade on a Mac, use the llama.cpp engine (`BACKEND=metal`).

## Use

```bash
BACKEND=mlx bash scripts/build.sh
bash scripts/serve.sh --backend mlx --model <MLX model directory or Hugging Face repo> --q8
```

or in Python:

```python
import mlx_lm
from qloth_mlx import enable_keqv

model, tokenizer = mlx_lm.load("<model>")
enable_keqv(model)  # raises ValueError if the model is not eligible
```

## Tests

`pytest mlx/tests` runs the real `mlx-lm` Gemma 4 model with random weights and the 26B-A4B attention geometry. It also runs on Linux with `pip install "mlx[cpu]"`.

Verified with random weights on the MLX CPU backend and on the virtualized Apple GPU of the GitHub macOS runner (`float32`, `float16`, `bfloat16`). A full model and the speed on a real Mac have not been tested.
