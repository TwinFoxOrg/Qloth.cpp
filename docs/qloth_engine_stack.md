# Qloth-Engine パッチスタック: k_eq_v KV 圧縮と適応 n_max（2026-12-01, CPU 検証）

すべて CPU 上で実施しました。ローカル GPU、Colab、Modal は使っていません。L4 での実測は `scripts/research/colab_verify_qloth_engine.py` で行います（未起動）。

> **L4 での確定（2026-12-02、Modal L4）**: 推奨構成は `QLOTH_KEQV=1` + vp48k drafter + **固定** `--spec-draft-n-max 3` です。stock MTP に対して 4k で +3.7%、16k で +9.4%、32k で +5.5% 速く、一致させた全軌跡で勝ちました。適応 n_max は L4 では固定 n3 に負けるので、オプトインのまま使いません。詳細は `qloth_engine_v1_l4_verify.md` の「32k dip ablation」を参照してください。

## パッチ（`patches/`、適用順）

| パッチ | 内容 | 規模 | 有効化 |
|---|---|---|---|
| `qloth_drafter_vocab_prune.patch` | vp48k drafter（既存） | — | drafter GGUF |
| `qloth_spec_trace.patch` | `[QSTEP]/[QTOKS]/[QTIME]` トレース（既存、計測専用） | — | `QLOTH_SPEC_TRACE=1` |
| **`qloth_keqv_kv_compress.patch`** | Gemma 4 global KV を `[V 512 \| K_rope 128]` の 1 行で保持 | 14 ファイル +236/−24（手書きの C++ 約 190 行、CUDA 約 35 行、テスト 9 行） | `QLOTH_KEQV=1` |
| **`qloth_adaptive_nmax.patch`** | EWMA 受理率に基づく draft 長の適応 | 3 ファイル +106/−1 | `--spec-draft-adaptive` |

- **`git apply --check`**: ローカルの `~/.unsloth/llama.cpp`（b12827-mix-034de92 = P0/P3 で使ったソース）では、4 本を単独でも、順に重ねても適用できました。upstream の **b12845** でも、エンジン系の 3 本（vocab_prune / keqv / adaptive）と spec_trace は通ります。通らないのは既存の `qloth_bench_mmid_gemma4.patch`（P0 のベンチ補助）だけです。
- **CPU ビルド**: b12827-mix と b12845 の両方で、スタックを当てた状態のビルドが通りました（`llama`、`llama-speculative-simple`、`test-backend-ops` ほか）。
- **CUDA**: nvcc 13.0 で sm_86 と sm_89 向けにコンパイルのみ確認しました。`fattn.cu` と、640 用インスタンス 3 本（ncols1 = 1/2/4 × ncols2 = 8）が通っています。decode 用の (1,8) カーネルは 246 レジスタでスピルなし、(2,8) は 254 レジスタでスピルなし、prefill 用の (4,8) は 68 B のスピルがあります。参考までに、既存の 512/512 版も 56 B スピルしています。GPU 上での実行は未確認です。

## Diamond #2: k_eq_v による global KV 圧縮

### 設計からの変更点

1. **GGUF の後処理は不要です（ロード時に導出します）。** `m = k_norm_w ⊙ mask` はグラフ内で作ります。`mask` は `step(rope_freqs − 1)` を 2 回連結したもので、`rope_freqs` は回転する次元が 1、回転しない次元が 1e30 です。回転するペア数 P は、ロード時に `rope_freqs`（1 KB）をファイルから読んで求めます（`[1]*P + [≥1e20]*rest` であることも検証します）。このため **既存の Gemma 4 GGUF すべてがそのまま対象になり**、`add_keqv_metadata.py` は作っていません。条件（global 層に v_proj がない、k_norm と rope_freqs がある、partial rope である）を満たさない場合は、理由を warning に出して標準の KV にフォールバックします。
2. **`V_is_K_view` は `DKQ > DV` に一般化していません。** そうすると MiMo の (192, 128) も V-view 扱いになって壊れます。条件は `DKQ == 576 || DKQ == 640` とし、カーネル選択の側で「V が K の prefix view である」ことを実行時に確認します。
3. **MTP drafter への対応。** gemma4-assistant は target の global KV（層 29）を共有しているので、assistant 側の Q にも Q' 変換を入れています。KV cache の `get_k` と `get_v` は、行の幾何を hparams ではなくテンソルの形から取るようにしました。これで、共有層のように行が `[V|K_rope]` になっている場合も正しく読めます。
4. **細部の修正。** V cache がない場合の `set_input_v_idxs` のクラッシュを防ぐため `->buffer` で確認するようにしました。`type_v()` と共有ログの null 安全化、state 保存・読込の行サイズのテンソル基準への変更も入れています。K-shift は無効にしました（K_rope を詰めて保存しているため）。量子化 KV の Hadamard は、K-only の層で `v_rot = k_rot` として出力の逆回転を K と揃えています（640 = 5 × 128 ブロックで、V の 512 次元はちょうど 4 ブロックです）。
5. **CUDA の kv_rows。** `fused_kv_rows` は FA を使うと既定で有効になるので、640 の経路でも kv_rows を受け付けます（MMA カーネルは K と V を同じ行インデックスで読みます）。

### CPU 検証（`artifacts/research/qloth_engine_cpu/`）

- **KV サイズ**: global KV は 20.0 → 12.5 MiB / 1024 cells（**−37.5%**）。SWA 側は 200 MiB のまま変わりません。
- **グラフ内の代数**: 実際の層 5 の活性（699 トークン）で、`max|QK − Q'C| = 1.0e-6` でした（スコア最大 15.3）。`K_N / V_N` の比は全トークン・全ヘッドで一定で、相対誤差は 1.1e-7 です。
- **層単位の attention 誤差（実活性、fp64 基準）**: `keqv_layer5_error_real.json`

  | 構成 | 相対 RMS 誤差 |
  |---|---|
  | keqv fp32（代数のみ） | 5.0e-8 |
  | stock f16 | 3.726e-4 |
  | **keqv f16** | **3.717e-4** |
  | stock q8_0 | 9.92e-3 |
  | keqv q8_0 | 1.014e-2 |

- **end-to-end KLD（256 位置、fp32-KV の stock を基準）**: `keqv_parity_cpu.jsonl`

  | 構成 | KLD mean |
  |---|---|
  | stock f16 FA | 0.157 |
  | keqv f16 FA | 0.111 |
  | stock q8_0 | 0.130 |
  | keqv q8_0 | 0.075 |
  | stock f16 no-FA | 0.095 |
  | keqv fp32 no-FA（代数的に厳密） | 0.099 |

  ただし、代数的に厳密な keqv fp32 が 0.099 になる点に注意してください。**この IQ2 MoE モデルでは、1e-7 程度の摂動でも後段のエキスパートルーティングが反転し、KLD がおよそ 0.1 になります。** このため end-to-end KLD では差を判別できません。品質の主な根拠は上の層単位の誤差です。
- **MTP（vp48k、CPU、96 トークン、コード問題）**: stock n3、keqv n3、stock adaptive、keqv adaptive の 4 通りすべてで **greedy 出力が一致しました**。keqv でも drafter の受理率は stock と同じでした（81 draft / 73 accept）。別のスモーク（1k ctx、256 トークン）では 107 トークン目で分岐しました。stock でも n_max を変えるだけで 22 トークン目から分岐するので、これは KV の丸めノイズの範囲です。「品質ロス 0」は「KV の丸め誤差の範囲内（f16 では stock と同等）」と表現するのが正確です。

## Diamond #3: 適応 n_max

- **方式**: 列ごとに、受理した draft 位置と棄却した位置の数を減衰カウント（decay 0.9 / step、事前分布 a0 = 0.7、重み 2）で持ちます。そこから位置ごとの受理率 a を幾何分布の MLE として推定し、`(1 − a^{n+1}) / (1 − a) / (1 + ρ·n)` を最大にする n ∈ [1, n_max] を選びます。ρ は draft 1 トークンのコストと verify 1 回のコストの比です（`--spec-draft-adaptive-cost`、既定 0.25 は vp48k で測った値）。
  - `common_speculative_draft` と `common_speculative_accept` に組み込んだので、`llama-speculative-simple` と `llama-server` の両方で効きます。
  - draft-mtp が呼び出しごとの `dp.n_max` を守るように 1 行変更しました。これがないと「4 本 draft してから切り詰める」動きになり、draft の計算が減りません。
- **出力**: target の verify は変わらないので、greedy 出力の保証は固定 n_max のときと同じです。ただし verify のバッチ形状が変わるため、**固定 n_max との bit 一致は保証されません**。stock でも n_max を変えるだけで出力は変わります。
- **オフライン replay**（`scripts/research/replay_adaptive_nmax.py` → `artifacts/research/adaptive_nmax_replay.{json,txt}`）: P3 の実トレースを使いました。
  - トークン位置ごとの受理可否は、各トレースが参照出力から分岐する前の観測だけを使って組み立てています。
  - ステップ時間は `α + β·n` で、p_min = 0 の 16 run に当てはめています（R² 0.977）。
  - 固定 n = 1..4 の実測 tok/s に対する再現誤差は、平均 2.5%、最大 5.6% です。

  | 対象 | 固定 n3 | **適応（既定）** | ドメイン別に最適な固定 n（上限） | ブリーフの閾値則（0.58 / 0.72） |
  |---|---|---|---|---|
  | UD full262k | 116.5 | **119.0（+2.1%）** | 120.2（+3.1%） | +0.2% |
  | UD vp48k | 123.3 | **125.8（+2.0%）** | 126.3（+2.4%） | −0.4% |
  | TF vp48k | 110.3 | **110.7（+0.3%）** | 111.7（+1.2%） | −1.7% |

  ドメイン別では、code が +4.5〜6.4%、math が +1.5〜1.9%、ja が +0.4〜1.7%、en が −2.3〜+0.5% です。**「+4〜7%」は code 単体の値で、ドメイン平均では +2% 前後です。** ドメインごとの最適固定 n という上限自体が +1.2〜3.1% しかありません。

## Colab L4 での検証（未起動）

`scripts/research/colab_verify_qloth_engine.py`（VM 上で実行し、レイアウトは P0/P3 と同じ `/content/q`）。フェーズは `build → ops → parity → vram → bench → mtp → report` です。

- **ops**: `test-backend-ops` で、640 の V-is-K-view と、512/576 の回帰テストを CUDA と CPU で比較します。
- **parity**: GPU 上で stock と keqv の KLD を比べます（f16 / q8_0、短文と 16k ctx）。
- **vram**: 4k / 16k / 32k で KV と VRAM のピークを測ります。
- **bench**: tg128 を深さ 4k / 16k / 32k で測ります。
- **mtp**: P3 の既定から全部入りまでの 5 構成 × 3 ctx × 4 ドメインで、tok/s、VRAM、greedy 出力の一致を見ます。

ローカルでは縮小構成（1k ctx、CPU）でスモークテスト済みで、パース、JSON 出力、レポート生成が動くことを確認しています。長い文脈用のプロンプトは実際のトークナイザで 3.4k / 15.3k / 31.3k トークンになっており、`-c ctx+512` に収まります。
