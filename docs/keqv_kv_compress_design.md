# Diamond #2: k_eq_v＋partial RoPE による Global KV 圧縮（設計と検証, 2026-12-01）

検証スクリプト: `scripts/research/verify_keqv_kv_compress.py`（CPU / NumPy のみ）。結果: `keqv_kv_compress_verify.json`（**PASS**）。

## 1. 前提（実物で確認済み）

| 項目 | 値 | 出典 |
|---|---|---|
| global 層 | L5, 11, 17, 23, 29（5 層） | HF `config.json` の `layer_types` |
| global の head_dim / KV heads / Q heads | 512 / 2 / 16（GQA 8） | `global_head_dim`, `num_global_key_value_heads` |
| k_eq_v | `attention_k_eq_v: true`（global 層のみ v_proj なし） | HF `modeling_gemma4.py` L1154 |
| V | `v_norm(k)` = 重みなし RMSNorm | HF L1224, llama.cpp `gemma4.cpp:333` |
| K | `rope(k_norm(k))`、k_norm の重みは `w` そのまま（1+w ではない） | HF `Gemma4RMSNorm` |
| RoPE | proportional、partial_rotary 0.25、NEOX（ペア i, i+256）、θ=1e6 | HF `_compute_proportional_rope_parameters` |
| 回転する次元 R | **{0..63} ∪ {256..319}**（連続 128 次元ではない） | 同上。llama.cpp は n_rot=512＋`rope_freqs`=[1]×64＋[1e30]×192 で同じ配置 |
| SWA 層 | 25 層、8 KV heads × 256、v_proj あり → 対象外 | config |

したがって回転しない 384 次元 N では `K_N = w_N ⊙ V_N` が厳密に成り立ちます（検証で max|K_N − w⊙V_N| = 0）。K が V に対して持つ情報は R の 128 次元だけです。

## 2. 変換

KV head ごとに 1 行 640 次元 `C = [V (512) | K_R (128)]` を保存します。

- Q 側: `Q' = [Q ⊙ m (512) | Q_R (128)]`。`m = w_k`（N 上）、`0`（R 上）。
- `Q'·C = Σ_N Q_n w_n V_n + Q_R·K_R = Q·K` なので、スコアは代数的に同一です。
- **V = C[:, :512] は先頭 prefix の view** です。これは DeepSeek MLA（DKQ=576, DV=512）と同じ形で、W_o は変更不要です。

依頼の記述から 2 点修正しています。

1. **「w_knorm を W_q に折り込む」は不可能です。** W_q の直後に q_norm（RMSNorm）があるので、W_q の列スケールは RMS 正規化で打ち消されます。折り込み先は q_norm の重み（N 上で `w_q·w_k`）か、RoPE 後に [512] ベクトル `m` を掛ける 1 op です。R 上を 0 にするマスクがどのみち必要なので、**`m` を 1 回掛ける方式が最小**です。
2. **W_o の列置換は不要です。** `[V | K_R]` の並びなら V は自然順のままです。`[V_N | V_R | K_R]` の並びにすると置換が必要になりますが、こちらも検証済み（variant B）です。

## 3. 検証結果（`verify_keqv_kv_compress.py`）

| ケース | スコア max diff | attn 出力 max diff | o_proj max diff | 参考 |
|---|---|---|---|---|
| fp64（HF RoPE） | 1.6e-13 | 1.5e-13 | 5.3e-14 | **代数的に恒等**（丸め誤差のみ） |
| fp32（HF RoPE） | 9.2e-5 | 8.9e-5 | 2.7e-5 | |スコア| 最大 135 → 相対 7e-7（fp32 の ulp 水準） |
| fp32（llama.cpp RoPE, freq_factor 1e30） | 9.2e-5 | 8.9e-5 | 2.7e-5 | 1e30 による sin≈0 も K_N 一致に影響なし（diff 0） |
| fp32, T=512, seed 1 | 1.4e-4 | 1.5e-4 | 3.8e-5 | |
| 置換レイアウト B（W_o 列置換） | — | 9.0e-5 | 2.6e-5 | |

- **fp32 のノイズ床**: 同じ stock グラフを fp32 と fp64 で比べると、o_proj で 2.3e-5 の差が出ます。圧縮版の fp32 と fp64 の差は 2.5e-5 です。**依頼の「max_abs_diff < 1e-5」は、スコアが ~135 のこの設定では stock 自身も満たせません**。判定は「fp64 で恒等」かつ「fp32 誤差が stock のノイズ床の 1.5 倍以内」かつ「o_proj の相対誤差 < 1e-5」としました。
- **f16 KV cache の場合**: stock は `f16(w⊙V)` を、圧縮版は `w⊙f16(V)` を使うので、**ビット一致にはなりません**。exact fp32 に対する誤差は stock が RMS 9.743e-4 / max 0.0285、圧縮版が RMS 9.738e-4 / max 0.0244 で、**同等かやや良い**です。「品質ロス 0.00%」は「KV cache の丸めノイズの範囲内」と言い換えるべきです。実機では `llama-perplexity --kl-divergence` で stock 比 KLD ≈ 1e-5 台を確認する必要があります。

## 4. llama.cpp パッチ設計（`~/.unsloth/llama.cpp`, b12827 系）

| # | ファイル | 変更内容 | LOC |
|---|---|---|---|
| 1 | 新規 `scripts/.../gguf_add_keqv_fold.py`（gguf-py） | 既存の GGUF に `blk.{5,11,17,23,29}.attn_q_kfold.weight`（F32[512] = w_k⊙1_N）と KV フラグを追加します。**重みの再量子化は不要**で、元テンソルはビット不変、+10 KB です。 | ~40 |
| 2 | `src/models/gemma4.cpp` | `attn_q_kfold` を optional で load します。global 層かつ wv なしかつ kfold ありの場合に、`Q' = concat(Q⊙m, Q[0:64], Q[256:320])`、`Kc = concat(V, K[0:64], K[256:320])` → `build_attn(..., Kc, Vcur=nullptr, ...)` とします。 | ~35 |
| 3 | `src/llama-hparams.{h,cpp}` | 層ごとの「cache 上の K 次元」（640）と「V は K の prefix」フラグを追加します。**`n_embd_head_k(il)` は変えません**（wq の shape や Q の reshape に使われているため）。 | ~15 |
| 4 | `src/llama-kv-cache.cpp` | 該当層で `has_v=false`（MLA の `is_mla` 分岐を層単位に一般化）、K を 2×640 で確保します。`get_k` の head 次元を 640 に、`get_v` を K の prefix view（ne0=512、nb1=640 要素ぶん）に、`cpy_v` はスキップします。量子化 KV の Hadamard（attn_rot）は 640 → 128 ブロックなので V prefix は 4 ブロック丁度になりますが、v_rot を k_rot と揃えるか、該当層で無効化します。 | ~40 |
| 5 | `ggml/src/ggml-cuda/fattn.cu` | dispatch に `case 640`（ncols2=8 の GQA 版）、カーネル選択に `case 640: V->ne[0]==512 && gqa_opt` を追加します。 | ~20 |
| 6 | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | `V_is_K_view = DKQ == 576` を `DKQ > DV` に一般化し、(640,512) の config 行を Turing/Ampere/Ada 表に追加します（例: nbatch_fa 64, nbatch_K2 160, nbatch_V2 128, nstages 1）。smem は約 42 KB で、sm_86 の上限 99 KB に収まります。 | ~15 |
| 7 | `template-instances/generate_cu_files.py` ＋生成物 | `HEAD_SIZES_KQ += [640]`、`V_OVERRIDE[640]=512`、ncols2 は 8 に限定します。 | ~5＋生成 |
| 8 | `tests/test-backend-ops.cpp` | FA の (640,512, gqa 8) ケースを追加します。CPU の FA は DK≠DV に対応済み（MLA）なので、それを参照にします。 | ~5 |

- 手書きは**約 170 LOC**＋インスタンス生成で、1〜2 日規模です。
- **FA はそのままでは動きません**。CUDA FA にあるのは (512,512) と (576,512) だけで、(640,512) は新規インスタンスが要ります。ただし MLA 用の「V は K の view」経路（`V_is_K_view`、`fattn-common.cuh:94` の検出、K→f16 変換の再利用）が既にあるので、**カーネル本体の改造は不要で、テンプレート追加と条件 1 行の一般化で済みます**。
- RTX 3060（sm_86）では head 512 のデコードは vec カーネルの対象外（≤256）で MMA が使われるので、tile / vec の 640 版は不要です。
- 変換は**ロード時ではなく GGUF の後処理**（#1）で行います。小さい F32 テンソルを 1 本足すだけなので、IQ2_M 本体の再エクスポートは不要です。

## 5. VRAM と速度の見積もり

global KV（5 層 × 2 heads）/ token: stock **20 KiB** → 圧縮後 **12.5 KiB**（f16）。q8_0 なら 10.6 → 6.6 KiB です。SWA cache（25 層、窓 1024＋ubatch）は約 300 MiB（f16）で固定です。

| ctx | global KV stock → 圧縮（f16） | KV 合計（SWA 込み） | 削減 |
|---|---|---|---|
| 8k | 160 → 100 MiB | 460 → 400 MiB | −13% |
| 16k | 320 → 200 MiB | 620 → 500 MiB | −19% |
| 32k | 640 → 400 MiB | 940 → 700 MiB | −26% |
| 64k | 1280 → 800 MiB | 1580 → 1100 MiB | −30% |
| 128k | 2560 → 1600 MiB | 2860 → 1900 MiB | −34% |

- KV に 1 GiB 割ける場合の最大 ctx（SWA 込み）は、f16 で約 37k → **約 59k**、q8_0 で約 83k → **約 133k** です。
- デコード速度は、FA が帯域律速と仮定し、監査の 7.34 µs/MiB と短 ctx での 15.9 ms/step（63 tok/s）を使った**上限見積もり**です。

  | ctx | stock | 圧縮後 | 向上 |
  |---|---|---|---|
  | 16k | 54.8 tok/s | 57.6 tok/s | +5% |
  | 32k | 48.5 tok/s | 53.1 tok/s | +9.5% |
  | 128k | 28.8 tok/s | 36.2 tok/s | +26% |

  QK の内積は 512 → 640 次元（+25% FLOPs、ゼロの 128 次元を含む）に増えますが、tensor core 上なので律速にはなりません。実測が必要です。
- 短い ctx（≤ 8k）では効果は小さいです。この案の価値は**長文脈の VRAM と速度**にあります。

## 6. 次の段階（任意）

- **−50%（V のみ 512 を保存）**: K_R は `rope_pos(w_R⊙V_R)` なので、FA カーネル内でキー位置から RoPE を掛ければ再計算できます（RoPE-on-read）。ただし KV 位置テンソルを FA に渡すカーネル改造が要り、侵襲的です。#2 の効果を実測してから判断します。
- **ゼロの 128 次元の無駄**: Q' の head 部の R 位置は常に 0 です。DKQ=640 のうち 20% は無駄な FLOPs ですが、メモリは無駄になりません。
