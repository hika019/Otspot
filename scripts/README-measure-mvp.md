# issue 121 計測 MVP — known-solution 生成器と共通計測ハーネス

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
python3 scripts/gen_measure_mvp.py --tier full && \
bash scripts/measure_baseline.sh --suite-root data/measure_mvp \
    --run-root bench_results/measure_mvp_run --timeout 600 --ext-timeout 900 \
    --mem-max 12G --jsonl bench_results/measure_mvp_baseline.jsonl \
    --table-out bench_results/measure_mvp_baseline.md
```

- オラクル再検証 (`--verify`) は既定 ON (full tier でも秒オーダー。使い捨て
  実行のみ `--no-verify` で明示的に落とす)。旧 `--verify` フラグは互換のため
  受け付ける。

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
- QP: `c := -(Q x0 + Aᵀλ0)`, `b := A x0` で `(x0, λ0)` が KKT 点。Q の SPD は
  対称化後の行優対角から保証する: 対称行列の行和は格納 upper 側だけでなく
  鏡像の lower 側 entry も含むため、生成器は `diag_i = R_i + margin`
  (`R_i` = 対称化 off-diag 行和、`margin` = 2.5·bw·1.0、根拠は
  `gen_measure_mvp.py` の定数ブロック) で置く。Gershgorin により固有値は
  すべて `[q_ii − R_i, q_ii + R_i]` の和集合に入り `q_ii − R_i = margin > 0`
  だから `λmin ≥ margin > 0` (同時に `κ(Q) ≤ 1.8`、n・bw によらず有界)。
  生成時 `--verify` が (a) 書き出した entry からの行優対角再導出と (b) banded
  Cholesky の無 fixup 通過の二重チェックを行う。回帰テスト:
  `scripts/test_gen_measure_mvp.py` (実 baseline シードで対称化行優対角を主張
  — 旧実装は upper 側のみ数えていたため revert で決定的に fail)。
- MILP knapsack: 生成器が有界ナップサック DP (二分分割) で厳密最適値を計算。
- MILP cover: 全行 dual `y=1` が双 feasible (各列のコスト ≥ 被覆行数) ⇒ LP 下界
  k、pair 列でコスト k の被覆が構成可能 ⇒ 最適値 = k。capping 行により
  identity 解は排除され B&B に仕事が残る。

## 計測規約 (レビュー follow-up で確定)

### swap 無効での計測

`measure_solve.py` の scope は `MemorySwapMax=0` (swap 無効) で attach する。
swap を許可すると (1G でも) MemoryMax 超過が swap 退避に逃げて `MEMCG_OOM`
分類が発火せず、OOM 規律が緩むことが実測で確認されたため (1G cap 下で
footprint 1.5G が生存 exit 0)。超過は即座の cgroup kill になる。
**互換注記**: `bench_results/measure_mvp_baseline.jsonl` の既存 LP / MILP 行
(commit be03128b 計測分) は `MemorySwapMax=1G` 下の実測である。それらの
peak / run_class と swap 無効化後に計測した行を直接比較する際は、peak が
swap 分だけ低く出た可能性があることを考慮すること (QP 行は swap 無効で
再計測済み)。

### 計測バイナリの識別 (baseline 成果物)

- JSONL の `commit` フィールドの意味は **計測ビルドの HEAD** — その solve を
  実行したバイナリを build した時点の `git rev-parse HEAD` レポート時値。
  ツリーが dirty のままビルドした成果の数值は commit では識別できないため、
  baseline 計測は必ず working tree clean・commit 済みの HEAD でビルドした
  バイナリに対して行うこと。
- Rust ツリーの識別の書き方: 成果物側は `commit` (SHA) + `branch` 参照情報。
  対話・報告で Rust 側ソースを指すときはこの commit SHA で指す。Python
  ハーネス側のみの変更でバイナリが同一の場合は、JSONL 上の `commit` は
  「計測時にチェックアウトされていた HEAD」であり、その場でビルドした
  バイナリがどの commit のソースかはビルド記録側で担保する。
- commit 表記だけでは dirty 判定・バイナリ同一性検証ができない。計測バイナリ
  自体の sha256 を成果物に記録する予定 (issue 132 で導入)。それまでは上記
  「clean ツリーの HEAD からビルド」運用が規律の担保。

### QP 系統の residual pf/df/gap が null の意味

`qps_benchmark` は収束時残差 (`pf= df= gap=`) を結果テーブル行の note として
のみ出力し、既知解なしの CHECKED[no_ref] 経路では残差行自体が出ない。
そのため baseline JSONL の QP 行は `residual.{pfeas,dfeas,gap} = null` が
**正常値** (計測不可を 0 で埋めない null 規律)。既知解アーティファクトでは
受容判定を残差ではなく `known_objective` との一致 (`obj_rel_err` ≤
`--obj-tol`, `obj_match`) で代替する。null を見たら「未計測」であり
「残差ゼロ」ではない。

### 時刻分解能 (µs) と既存消費者

`qps_benchmark` / `bench_qplib` の `PARSE_DONE` / `SOLVE_DONE` 行は小数 6 桁
(µs 分解能) の秒を出力する (milp_solve 側の `parse_ms:` 等 µs キーと分解能を
揃えた。旧 %.2s/%.3s では parse_ms/solve_ms が 10ms/1ms 量子化されていた)。
既存消費者の確認済み無影響: `bench_parallel.sh` は `^(PARSE_|SOLVE_)` 行を
集計から除外 (`scripts/bench_parallel.sh` awk フィルタ)、`solver_bench.sh` は
これらの行を消費しない (`PARSE_ERROR` ステータス語のみ)、生の行フォーマッタ
を解釈するのは `measure_report.py` のみで小数桁数に依存しない。CI
(measure-mvp.yml) が smoke ログの µs 分解能を grep ゲートで張っている
(`[0-9]+\.[0-9]{4,}s`。%.2s/%.3s への revert では成立せず red)。

### 系統別再生成・部分再計測

`--families` は `measure_report.py` の `plan` / `build` 双方が同じ意味論で
受け付ける (baseline の該当 family 行だけを作り直す運用)。系統をまたいだ
行の引き継ぎ (据え置き) は JSONL 行のマージで行う: 再生成・再 solve した
family の行のみ新計測分に置換し、他 family の行 (計測時 commit を含む) は
そのまま残すこと。

## 拡張: SOCP/QCQP・metamorphic・規模 sweep (issue 132 第 1 ラウンド)

conic 系統の known-reference ベンチ (CBF 生成 + cvxpy/CLARABEL 独立オラクル
manifest)、metamorphic 検証 (行・列置換 / 目的 scale / 制約 row scale / seed)、
規模 sweep ランナーは **`scripts/README-bench-infra.md`** を参照。本 MVP の
harness (measure_solve.py の scope + 分類、null 規律) を共有するが、
`bench_parallel.sh` / Measure MVP workflow / 本 README の計測手順は
無変更・独立 (新スクリプト追加のみ)。
