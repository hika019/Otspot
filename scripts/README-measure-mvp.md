# Issue #121 計測 MVP — known-solution 生成器と共通計測ハーネス

性能・メモリ・work counter の再現可能な baseline を取るための最小構成。
既存の `bench_parallel.sh` / `solver_bench.sh` は**使わず・変えず**に、独立の
ハーネスとして置く (既存 suite の挙動は不変)。

## 構成

| ファイル | 役割 |
|---|---|
| `gen_measure_mvp.py` | LP / QP / MILP の 3 系統生成器。既知解 (LP: 双対構成、QP: KKT 構成、MILP: DP オラクル / cover 双対証明) を `meta.json` に持つ。tier `ci`/`dev`/`full` × 3 規模 × 2 seed。`--verify` で独立オラクル再検証 |
| `measure_solve.py` | 1 solve を `systemd-run --user --scope -p MemoryMax=…` の専用 cgroup で実行。peak RSS を cgroup `memory.peak` + wait4 rusage の二重取得し、`EXTERNAL_TIMEOUT` / `MEMCG_OOM` / `CRASH` を終了コードから分離分類 |
| `measure_baseline.sh` | suite の全問題を順次 (または jobs 並列) で solve し JSONL + 表を生成 |
| `measure_report.py` | ログ→JSONL レコード化 (`build`)、実行計画出力 (`plan`)、スキーマ検証 (`check-schema --require-all-ok`) |

計装 (すべて env ゲート、既定は無効 = 既存ベンチ経路にオーバーヘッドなし):

- `OTSPOT_ALLOC_STATS=1` — mimalloc ラッパ (`otspot-dev::allocstats`) が
  alloc/free の bytes・count を累計。`milp_solve` は `alloc_bytes:` 等のキー、
  `qps_benchmark` は `ALLOC_STATS:` 行で出力。
- `OTSPOT_MIP_WORK_STATS=1` — `mip::presolve.rs` の `build_rows` (ノード毎の
  CSC 全走査) の呼び出し回数・走査 nnz を `build_rows_calls:` /
  `build_rows_scanned_nnz:` として出力 (threads=1 で帰属確定)。
- `--solve-diagnostics` (qps_benchmark 既存) — IPM work counters
  (kkt_schur_builds 等) を JSONL の `counters` に全量残す。
- `milp_solve` の `parse_ms:` は常時出力 (既存 key:value 消費者は key 読み
  のため追加キーは無害)。

## 手動 baseline 手順 (1 本)

```bash
python3 scripts/gen_measure_mvp.py --tier full --verify && \
bash scripts/measure_baseline.sh --suite-root data/measure_mvp \
    --run-root bench_results/measure_mvp_run --timeout 600 --ext-timeout 900 \
    --mem-max 12G --jsonl bench_results/measure_mvp_baseline.jsonl \
    --table-out bench_results/measure_mvp_baseline.md
```

- 実行は 1 問題 = 1 外部 scope。worker scope (MemoryMax=4GiB) の memcg-OOM で
  偽 SIGTERM しないため、必ずこのハーネス経由で行うこと。
- 出力 JSONL は 1 問題 1 行。未取得項目は `null` (ゼロで埋めない)。
  区別される失敗: `EXTERNAL_TIMEOUT` (外部 timeout) / `MEMCG_OOM`
  (MemoryMax 超過の cgroup kill) / `SOLVER_TIMEOUT` (solver 内部 timeout、
  status 側に記録) / `CRASH`。
- スキーマ検証: `python3 scripts/measure_report.py check-schema <jsonl>
  [--require-all-ok]` (CI の measure-mvp.yml と同じゲート)。

## CI スモーク (data/ 不要・生成器のみ)

`.github/workflows/measure-mvp.yml` が tier `ci` で
生成 → 18 問 solve → `check-schema --require-all-ok` を実行する。
user manager が無い環境では `measure_solve.py` は scope なし直接実行へ自動
降格 (peak は rusage 側で取得継続)。

## 生成器の正解値の根拠

- LP: `c = Aᵀy` 構成なので `{Ax=b, x≥0}` 上で目的値は恒等的に `yᵀb`。
  `x0 > 0` が実現可能かつ complementary slackness を満たす。行ペアは
  support 同一・係数非比例 (比例検出 presolve に潰されないための意図設計)。
- QP: `c := -(Q x0 + Aᵀλ0)`, `b := A x0` で `(x0, λ0)` が KKT 点。
  Q は帯状・優対角優位 ⇒ SPD (生成時 banded Cholesky で検証)。
- MILP knapsack: 生成器が有界ナップサック DP (二分分割) で厳密最適値を計算。
- MILP cover: 全行 dual `y=1` が双 feasible (各列のコスト ≥ 被覆行数) ⇒ LP 下界
  k、pair 列でコスト k の被覆が構成可能 ⇒ 最適値 = k。capping 行により
  identity 解は排除され B&B に仕事が残る。
