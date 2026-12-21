# Qloth.cpp 開発版の CPU ベンチマーク

2026年12月12日、Ryzen 5 5600G、GCC 16.2.1、論理 CPU 4 に固定。
比較元は `e7b78b6`。同じテストプログラムを旧版と新版のヘッダーでコンパイルした。
各項目はウォームアップ1回、計測7回の中央値を使い、旧・新・新・旧の順に実行して各版の中央値2個を平均した。
同一ホストで GPU 学習が並行していたため、絶対値には負荷によるばらつきがある。

| 処理 | 旧版 | 新版 | 速度比 |
|---|---:|---:|---:|
| グローバル注意 16 Q / 1 KV、2,048トークン、1ノード | 39.53 ms | 6.41 ms | 6.17倍 |
| グローバル注意 16 Q / 2 KV、同条件 | 41.07 ms | 8.79 ms | 4.67倍 |
| エキスパート検索、4,096スロット | 374.83 ns | 41.85 ns | 8.96倍 |
| エキスパート検索、1,024スロット | 454.20 ns | 79.40 ns | 5.72倍 |
| 262,144語彙の確率計算、top-k 40、top-p 0.95 | 38.71 ms | 5.19 ms | 7.45倍 |
| 65,536トークンの接尾辞オートマトン構築・提案、1トークンあたり | 919.97 ns | 348.32 ns | 2.64倍 |

計測対象は `engine_v2/include` の CPU 処理。キャッシュ検索は管理処理のみで、PCIe 転送と GPU 推論を含まない。
常用版の llama-server、CUDA カーネル、学習器の速度はこの表から推定できない。

## 再現方法

リポジトリのルートで実行する。CPU 番号は環境に合わせる。

```bash
set -eu
work=$(mktemp -d)
git archive e7b78b6 engine_v2/include | tar -x -C "$work"
g++ -std=c++20 -O3 -march=native -I"$work/engine_v2/include" engine_v2/tools/bench_cpu.cpp -o "$work/old"
g++ -std=c++20 -O3 -march=native -Iengine_v2/include engine_v2/tools/bench_cpu.cpp -o "$work/new"
for binary in old new new old; do
    echo "$binary"
    taskset -c 4 "$work/$binary"
done
cmake -S engine_v2 -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=NOTFOUND
cmake --build "$work/build" --target test_engine_v2
ctest --test-dir "$work/build" --output-on-failure
```

出力の `check` は計測処理の省略を防ぐ集計値。数値の検証には別途 CPU テストを使う。
注意計算は独立した2パスの参照値、確率計算は全件ソート、接尾辞検索は総当たりと照合する。
固定や層別の最低保持数があるキャッシュは順序付き索引を使う。通常の LRU は初めて固定が要求された時点で索引を構築する。
