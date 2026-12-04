# issue 132 ベンチ基盤 — SOCP/QCQP 生成器・metamorphic 検証・規模 sweep

#121 計測 MVP (`README-measure-mvp.md`) の拡張として、錐 (conic) 系統の
known-reference ベンチ基盤を置く。**既存の `bench_parallel.sh` /
Measure MVP workflow は使わない・変えない** (独立スクリプト追加のみ)。
Rust 側の変更なし — 生成・変換・検証はすべて python/harness 側。

## 構成

| ファイル | 役割 |
|---|---|
| `cbflib.py` | CBF (Conic Benchmark Format) の python 側 read/emit と円錐保存 metamorphic 変換。otspot-io cbf parser (`otspot-io/src/cbf/parser.rs`) が読むサブセットに限定 |
| `gen_conic_bench.py` | SOCP/QCQP 生成器 4 家族 + 独立オラクル (cvxpy/CLARABEL) manifest。規模は制約 nnz 予算 (`--scales`)。`--verify` 相当の内部点検証既定 ON |
| `conic_harness.py` | solve_cbf 実行 (measure_solve.py 経由) + 結果分類 + 計測バイナリ来歴 (sha256) |
| `run_conic_sweep.py` | 規模 sweep を 1 コマンド (生成→solve→JSONL/CSV/md 表)。`--jobs`/`--timeout` 明示 |
| `run_metamorphic.py` | 行・列置換 / 目的 scale / 制約 row scale の metamorphic 検証ランナー (FAIL 一覧) |
| `test_conic_bench.py` | 回帰テスト (stdlib; exit 0 = green。cvxpy があれば QR 意味論と変換の数値等価も検証) |

## 問題形式と入力規約

otspot の conic 入力経路は CBF (`examples/solve_cbf`)。CBF の行は仿射式
`a·x + b` を円錐ブロックに纏めたもの:

* `L+` / `L-` / `L=`: `a·x+b ≥ 0` / `≤ 0` / `= 0`
* `Q`: 先頭行が head、残り tail で `head ≥ ||tail||₂`
* `QR`: 先頭 2 行 `u,v`、残り `w` で `2uv ≥ ||w||²`, `u,v ≥ 0`

凸二次制約 (QCQP) は rotated cone で**厳密に**表現する
(epigraph 同値 — `||Lx+m||² ≤ r` を `u=r, v=0.5, w=Lx+m` の QR ブロックへ)。
空 ACOORD + BCOORD 定数の「定数仿射式」行を使う (otspot-io / otspot IPM
ともに実測受理確認済み)。

家族 (すべて連続。MISOCP は対象外):

| 家族 | 形 | 規模の取り方 |
|---|---|---|
| `socp_ball` | k× `||A_i x + b_i||₂ ≤ d_i·x + e_i` (band sparse) + x≥0, min c·x | nnz 予算で n, k を決定 |
| `socp_portfolio` | `||F x||₂ ≤ t` (密ファクタ), simplex, リターン下限, x≤ub, min t | nnz ≈ k·n |
| `qcqp_ball` | k× `||L_i x + m_i||² ≤ r_i` (QR), x≥0, min c·x (負係数混在) | nnz ≈ k·d·bw |
| `qcqp_portfolio` | min `||L x||²` (QR epigraph), simplex + 制約 | nnz ≈ k·n |

## 使い方

```bash
# 1) sweep 1 コマンド (生成 → solve → JSONL/CSV/md、既定 scales 10^3-10^5)
python3 scripts/run_conic_sweep.py --suite-root data/conic_bench \
    --run-root bench_results/conic_sweep_run \
    --jsonl bench_results/conic_sweep.jsonl --jobs 4 --timeout 120

# 2) metamorphic (規模 ≤10^4 の基準問題 × 5 変換)
python3 scripts/run_metamorphic.py --suite-root data/conic_bench \
    --out-root bench_results/metamorphic --max-scale 10000 --jobs 4

# 3) 生成だけ (オラクル値なし/検証スキップも可)
python3 scripts/gen_conic_bench.py --out data/conic_bench \
    --scales 1000,10000,100000 --seeds 1,2
# 10^6 は smoke 1 問のみ (予算指示): --scales 1000000 --skip 相当は
# 家族 1 つに絞って実施 → run_conic_sweep.py --scales 1000000 --families socp_portfolio --skip-generate
```

## 参照値の根拠 (CROSSCHECK)

* オラクルは **書き出した CBF ファイルを再パース**したモデルに対する
  cvxpy + CLARABEL 解 (otspot の conic IPM とは独立系統)。生成器メモリ上の
  意図ではなく実ファイルを基準にする。
* 各問題は feasible-by-construction: 内部点 x0 を先に描き RHS/閾値を余白
  付きで設定。内部点の円錐厳密余白 >0・等式残差 ≤1e-9 を毎生成で実測
  (`--no-verify` で明示的に落とすまで既定 ON)。
* CROSSCHECK 許容差は manifest `crosscheck` に開示
  (rel 1e-4 / abs 1e-7。ランナー側 `--obj-tol-rel/--obj-tol-abs` と大きい側を
  採用)。otspot 側 eps=1e-6、clarabel 既定 tol と独立。
* 計測バイナリの来歴 (sha256 / mtime / repo commit) を JSONL `_meta` に記録。

## 失敗の分類 (バグフロンティア 6 状態に寄せる)

`OK / OBJ_MISMATCH / NO_OPT_PROOF / NON_CONVERGED / SOLVER_TIMEOUT /
SOLVER_INFEASIBLE / PARSE_ERROR / UNSUPPORTED / EXTERNAL_TIMEOUT /
MEMCG_OOM / CRASH / KILLED_UNKNOWN / MISSING_RUN / NO_ORACLE`

* 外部 timeout・memcg OOM・クラッシュは `measure_solve.py` の run_class を
  素通し (solver 側の出力が途中でも解を 0 埋めしない — null 規律)。
* 「解が出た (③) ≠ 収束した (④)」、TIMEOUT (⑤) ≠ 非収束 (⑥) を
  上のクラスで分ける。判定則は `conic_harness.classify` の docstring。

## metamorphic 検証の意味論

| 変換 | 予測 optimum | 不変理由 |
|---|---|---|
| `perm` (行・列) | 基準値と同一 | 円錐保存置換 (Q/QR head 不動・tail 内部のみ、L 系は同種行间、列は全ブロック同時置換) は same-set 同値 |
| `objscale(2 / 0.5)` | alpha 倍 | 目的関数の正スカラー倍 |
| `rowsscale(2 / 0.5)` | 基準値と同一 | K が円錐なので `α(a·x+b) ∈ K ⟺ a·x+b ∈ K` (α>0) |
| `seed` | 各 seed が各自のオラクル値に一致 | seed 横断で optimum は一致しない (別 instance)。検証主張は「どの seed でも solver は独立オラクルと一致する」= seed に依存する solver 不安定性の排除 |

変換後ファイルには otspot solve に加えて **変換換算オラクル** (cvxpy 再 solve)
を当て、`予測値 == オラクル値` も同時に確認する — harness (変換実装) 側の
バグと solver 側の FAIL を分離するため。FAIL 一覧は md サマリに出す。

## 実測の記録

初回実測 (2026-12-04, worktree b132 / branch 0ab29b40 ベースの harness、
solve_cbf binary sha256=7970a909267f7d09…, mtime 2026-12-01T11:46,
conic/cbf/otspot-num 最終更新 commit 11-30 以降のビルド — Rust 側は無変更)。
eps=1e-6、jobs=4 (1m smoke は jobs=1)、外部 timeout 300s (1m は 600s)、
許容差 rel 1e-4 / abs 1e-7 (manifest 開示値)。

* 規模 sweep: 4 家族 × {10^3, 10^4, 10^5} nnz × 2 seed = **24 問生成・
  24 問 CROSSCHECK 一致 (100%)、FAIL 0**。最大 obj_rel_err = 3.7e-07
  (許容差 1e-4 に対し 3 桁の余裕)。solve 合計 wall 7.5s (jobs=4)、
  最大 peak RSS 104 MiB (10^5 規模)。分類内訳 {"OK": 24}。
* 10^6 smoke (`socp_portfolio_s1_b1000000`, nnz 980k、SOC 次元 20045):
  **OK**、obj_rel_err 2.2e-08、wall 13.8s、peak 185 MiB、iters 25。
* metamorphic: 16 基準問題 (≤10^4) × 5 変換 = **80 変換すべて予測変換と
  一致 (FAIL 0)**。変換換算オラクル (cvxpy 再 solve) も 80/80 で
  harness 側変換実装の健全性を同時に確認。最大 rel_err 3.9e-07。
* 初回生成で表面化した harness 側の欠陥 (solver FAIL ではない):
  (a) band 開始の格子化で制約から消える列 → 問題が真に非有界化
  (oracle=unbounded と otspot=Unbounded が一致し、生成器側と断定。
  commit 86716ff9 で修正 + 全列被覆 sentinel 追加)。
  (b) worktree での既定バイナリ解決失敗 (git 2.43 の未知フラグ rc=0 問題、
  commit 87cadfed)、(c) オラクルの非ベクトル化で 10^6 が未完 (0ab29b40)。
  生成器の修正はいずれも「症状隠し」ではなく原因側 (被覆・パス解決・
  計算量) への対処で、回帰テストが張ってある。

成果物 JSONL/CSV/md は `bench_results/conic_sweep.*`,
`bench_results/conic_1m.*`, `bench_results/metamorphic.*` (gitignored;
再現は上記コマンド 1 本ずつ、計 oracle 含め約 2 分)。

## 既知の限界・次ラウンド

* 二次参照オラクルは cvxpy/CLARABEL の単一系統 (環境の highspy 1.14 wheel
  には quadratic API が無く直接 solve 不能)。変換換算オラクルも同系統のため、
  metamorphic は「変換実装バグ」には感度があるが「manifest モデリング層バグ」
  には単独では非感度。サンプル数問を別系統 (scipy SLSQP + LP 下限サンドイッチ)
  で独立確認済み (rel_err ≤ 2.8e-10)。第 2 ソルバ系の導入は次ラウンド課題。
* 10^6 smoke は solve 通路のみ検証 (OK 実測)。生成器の内部点検証
  (check_interior_point) は O(nnz×m) でこの規模では実施していない —
  10^6 級の可行性検証は未実施として扱うこと。
* `socp_ball` b10^3 は原点角落ち (optimum≈2.8e-10、円錐が仕事をしない退化例)。
  qcqp_ball 相当の非退化化 (負係数混在) の移植は次ラウンド課題。
* holdout / 外部データ取得 (cblib 実物の保持 split) と nightly スケジュール
  化は未実施 (issue 132 の後続ラウンド)。
* MISOCP (INT + Q) は本ラウンド対象外 (`check_cbf_structure` が明示 reject)。
* `perm` は円錐ブロック順序の並べ替えを行わない (ブロック内のみ)。ブロック
  単位の順序置換は次ラウンドで追加可能 (Q/QR 同士の交換は同次元に限る)。
* 10^6 規模は smoke 1 問のみ (通路確認)。solve 時間が预算を超過した問題は
  EXTERNAL_TIMEOUT として記録し、規模刻みは manifest から再選択できる。
